mod extended;

use std::env;
use std::ops::{Deref, DerefMut};

struct Aligned {
    storage: Vec<f64>,
    start: usize,
    len: usize,
}

impl Aligned {
    fn zeros(len: usize) -> Self {
        let storage = vec![0.0; len + 7];
        let bytes = storage.as_ptr().addr();
        let start = ((64 - bytes % 64) % 64) / size_of::<f64>();
        Self {
            storage,
            start,
            len,
        }
    }
}

impl Deref for Aligned {
    type Target = [f64];

    fn deref(&self) -> &Self::Target {
        &self.storage[self.start..self.start + self.len]
    }
}

impl DerefMut for Aligned {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.storage[self.start..self.start + self.len]
    }
}

fn canon(x: f64) -> f64 {
    if x.is_nan() { f64::NAN } else { x }
}

fn sample(i: usize, salt: usize) -> f64 {
    (((i * 17 + salt * 13) % 101) as f64 - 50.0) * 0.015625
}

fn data(n: usize, salt: usize) -> Aligned {
    let mut x = Aligned::zeros(n);
    for (i, value) in x.iter_mut().enumerate() {
        *value = sample(i, salt);
    }
    x
}

fn axpy_at(y: &mut [f64], a: f64, x: &[f64]) {
    assert_eq!(x.len(), y.len());
    for (y, &x) in y.iter_mut().zip(x) {
        *y = canon(*y + a * x);
    }
}

fn dot_at(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len());
    let mut lanes = [0.0; 8];
    let mut x_chunks = x.chunks_exact(8);
    let mut y_chunks = y.chunks_exact(8);
    for (a, b) in x_chunks.by_ref().zip(y_chunks.by_ref()) {
        for i in 0..8 {
            lanes[i] += a[i] * b[i];
        }
    }
    let [s0, s1, s2, s3, s4, s5, s6, s7] = lanes;
    let mut sum = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
    for (&a, &b) in x_chunks.remainder().iter().zip(y_chunks.remainder()) {
        sum += a * b;
    }
    canon(sum)
}

fn axpy(n: usize, reps: usize) -> f64 {
    let x = data(n, 0);
    let mut y = data(n, 1);
    for i in 0..reps {
        axpy_at(&mut y, sample(i, 2), &x);
    }
    y[n - 1]
}

fn dot(n: usize, reps: usize) -> f64 {
    let mut x = data(n, 0);
    let y = data(n, 1);
    let mut checksum = 0.0;
    for i in 0..reps {
        x[0] = sample(i, 2);
        checksum += dot_at(&x, &y);
    }
    checksum
}

fn gemv(n: usize, reps: usize) -> f64 {
    let a = data(n * n, 0);
    let mut x = data(n, 1);
    let mut y = data(n, 2);
    let mut checksum = 0.0;
    for i in 0..reps {
        x[0] = sample(i, 3);
        for (destination, source) in y.iter_mut().zip(a.chunks_exact(n)) {
            *destination = dot_at(source, &x);
        }
        checksum += y[n - 1];
    }
    checksum
}

fn gemm_into(n: usize, c: &mut [f64], a: &[f64], b: &[f64]) {
    assert_eq!(c.len(), n * n);
    assert_eq!(a.len(), c.len());
    assert_eq!(b.len(), c.len());
    c.fill(0.0);
    for i in 0..n {
        let output = &mut c[i * n..(i + 1) * n];
        let input = &a[i * n..(i + 1) * n];
        for kk in (0..n).step_by(128) {
            let kend = (kk + 128).min(n);
            for jj in (0..n).step_by(128) {
                let end = (jj + 128).min(n);
                let dst = &mut output[jj..end];
                let mut k = kk;
                while kend - k >= 4 {
                    let [a0, a1, a2, a3]: [f64; 4] = input[k..k + 4].try_into().unwrap();
                    let b0 = &b[k * n + jj..k * n + end];
                    let b1 = &b[(k + 1) * n + jj..(k + 1) * n + end];
                    let b2 = &b[(k + 2) * n + jj..(k + 2) * n + end];
                    let b3 = &b[(k + 3) * n + jj..(k + 3) * n + end];
                    for j in 0..dst.len() {
                        dst[j] =
                            canon((((dst[j] + a0 * b0[j]) + a1 * b1[j]) + a2 * b2[j]) + a3 * b3[j]);
                    }
                    k += 4;
                }
                while k < kend {
                    axpy_at(dst, input[k], &b[k * n + jj..k * n + end]);
                    k += 1;
                }
            }
        }
    }
}

fn gemm(n: usize, reps: usize) -> f64 {
    let mut a = data(n * n, 0);
    let b = data(n * n, 1);
    let mut c = data(n * n, 2);
    let mut checksum = 0.0;
    for i in 0..reps {
        a[0] = sample(i, 3);
        gemm_into(n, &mut c, &a, &b);
        checksum += c[n - 1];
    }
    checksum
}

fn lu(n: usize, a: &mut [f64]) -> Vec<usize> {
    let mut pivots = Vec::with_capacity(n);
    for k in 0..n {
        let mut pivot = k;
        let mut magnitude = a[k * n + k].abs();
        for i in k + 1..n {
            let value = a[i * n + k].abs();
            if value > magnitude {
                pivot = i;
                magnitude = value;
            }
        }
        assert!(magnitude.is_finite() && magnitude != 0.0);
        pivots.push(pivot);
        if pivot != k {
            for j in 0..n {
                a.swap(k * n + j, pivot * n + j);
            }
        }
        let at = k * n + k;
        for i in k + 1..n {
            let lower = i * n + k;
            let multiplier = a[lower] / a[at];
            a[lower] = canon(multiplier);
            for j in 1..n - k {
                a[lower + j] = canon(a[lower + j] - multiplier * a[at + j]);
            }
        }
    }
    pivots
}

fn subtract_rhs(b: &mut [f64], i: usize, k: usize, coefficient: f64) {
    for j in 0..2 {
        b[i * 2 + j] = canon(b[i * 2 + j] - coefficient * b[k * 2 + j]);
    }
}

fn divide_rhs(b: &mut [f64], i: usize, diagonal: f64) {
    for j in 0..2 {
        b[i * 2 + j] = canon(b[i * 2 + j] / diagonal);
    }
}

fn lu_solve(n: usize, a: &[f64], pivots: &[usize], b: &mut [f64]) {
    for (i, &pivot) in pivots.iter().enumerate() {
        if i != pivot {
            b.swap(i * 2, pivot * 2);
            b.swap(i * 2 + 1, pivot * 2 + 1);
        }
    }
    for i in 0..n {
        for k in 0..i {
            subtract_rhs(b, i, k, a[i * n + k]);
        }
    }
    back_solve(n, a, b);
}

fn back_solve(n: usize, a: &[f64], b: &mut [f64]) {
    for i in (0..n).rev() {
        for k in i + 1..n {
            subtract_rhs(b, i, k, a[i * n + k]);
        }
        divide_rhs(b, i, a[i * n + i]);
    }
}

fn chol(n: usize, a: &mut [f64]) {
    for k in 0..n {
        let at = k * n;
        let d = a[at + k];
        assert!(d.is_finite() && d > 0.0);
        let root = d.sqrt();
        a[at + k] = root;
        for j in k + 1..n {
            a[at + j] = canon(a[at + j] / root);
        }
        for i in k + 1..n {
            let multiplier = a[at + i];
            let dest = i * n;
            for j in i..n {
                a[dest + j] = canon(a[dest + j] - multiplier * a[at + j]);
            }
        }
        a[at..at + k].fill(0.0);
    }
}

fn chol_solve(n: usize, a: &[f64], b: &mut [f64]) {
    for i in 0..n {
        divide_rhs(b, i, a[i * n + i]);
        for k in i + 1..n {
            subtract_rhs(b, k, i, a[i * n + k]);
        }
    }
    back_solve(n, a, b);
}

fn reflector_norm(n: usize, a: &[f64], k: usize) -> f64 {
    let mut largest = 0.0;
    let mut ssq = 1.0;
    for i in k..n {
        let x = a[i * n + k].abs();
        if !x.is_finite() {
            return x;
        }
        if x > largest {
            let ratio = largest / x;
            ssq = 1.0 + ssq * ratio * ratio;
            largest = x;
        } else if x > 0.0 {
            let ratio = x / largest;
            ssq += ratio * ratio;
        }
    }
    largest * f64::sqrt(ssq)
}

fn qr(n: usize, a: &mut [f64]) -> Vec<f64> {
    let mut strengths = Vec::with_capacity(n);
    let mut work = Aligned::zeros(n);
    for k in 0..n {
        let diagonal = k * n + k;
        let alpha = a[diagonal];
        let magnitude = reflector_norm(n, a, k);
        if magnitude == 0.0 {
            strengths.push(0.0);
            continue;
        }
        let beta = if alpha >= 0.0 { -magnitude } else { magnitude };
        let tau = 1.0 - alpha / beta;
        a[diagonal] = canon(beta);
        for i in k + 1..n {
            let at = i * n + k;
            a[at] = canon((a[at] / beta) / -tau);
        }
        work[k + 1..].copy_from_slice(&a[diagonal + 1..(k + 1) * n]);
        for i in k + 1..n {
            let at = i * n + k;
            axpy_at(&mut work[k + 1..], a[at], &a[at + 1..(i + 1) * n]);
        }
        axpy_at(&mut a[diagonal + 1..(k + 1) * n], -tau, &work[k + 1..]);
        for i in k + 1..n {
            let at = i * n + k;
            let scale = -tau * a[at];
            axpy_at(&mut a[at + 1..(i + 1) * n], scale, &work[k + 1..]);
        }
        strengths.push(tau);
    }
    strengths
}

fn qr_solve(n: usize, a: &[f64], strength: &[f64], b: &mut [f64]) {
    let mut largest: f64 = 0.0;
    for i in 0..n {
        let d = a[i * n + i].abs();
        assert!(d.is_finite());
        largest = largest.max(d);
    }
    let tolerance = largest * (n as f64 * f64::EPSILON);
    for i in 0..n {
        assert!(a[i * n + i].abs() > tolerance);
    }
    for (k, &tau) in strength.iter().enumerate() {
        if tau == 0.0 {
            continue;
        }
        for j in 0..2 {
            let first = k * 2 + j;
            let mut weight = b[first];
            for i in k + 1..n {
                weight += a[i * n + k] * b[i * 2 + j];
            }
            weight *= tau;
            b[first] = canon(b[first] - weight);
            for i in k + 1..n {
                let at = i * 2 + j;
                b[at] = canon(b[at] - a[i * n + k] * weight);
            }
        }
    }
    back_solve(n, a, b);
}

fn solve(n: usize, reps: usize, operation: &str) -> f64 {
    let mut a = Aligned::zeros(n * n);
    let diagonal = n as f64;
    for i in 0..n {
        a[i * n + i] = diagonal;
        for j in i + 1..n {
            let value = sample(i * n + j, 0);
            a[i * n + j] = value;
            a[j * n + i] = value;
        }
    }
    let mut rhs = data(n * 2, 1);
    let mut checksum = 0.0;
    for i in 0..reps {
        a[0] = diagonal + sample(i, 2);
        rhs[0] = sample(i, 3);
        let mut factor = a.to_vec();
        let mut b = rhs.to_vec();
        match operation {
            "lu" => {
                let pivots = lu(n, &mut factor);
                lu_solve(n, &factor, &pivots, &mut b);
            }
            "chol" => {
                chol(n, &mut factor);
                chol_solve(n, &factor, &mut b);
            }
            "qr" => {
                let strength = qr(n, &mut factor);
                qr_solve(n, &factor, &strength, &mut b);
            }
            _ => unreachable!(),
        }
        checksum += b[0];
    }
    checksum
}

fn main() {
    let mut args = env::args().skip(1);
    let operation = args.next().expect("operation");
    let n: usize = args.next().expect("size").parse().expect("integer size");
    let reps = args
        .next()
        .expect("repetitions")
        .parse()
        .expect("integer repetitions");
    assert!(n > 0);
    let checksum = match operation.as_str() {
        "axpy" => axpy(n, reps),
        "dot" => dot(n, reps),
        "gemv" => gemv(n, reps),
        "gemm" => gemm(n, reps),
        "lu" | "chol" | "qr" => solve(n, reps, &operation),
        "fft" => extended::fft(n, reps),
        "mat4_mul" => extended::mat4_mul(reps),
        "mat4_inverse" => extended::mat4_inverse(reps),
        "transform_point" => extended::transform_point(reps),
        "slerp" => extended::slerp(reps),
        "moments" => extended::moments(n, reps),
        "quantile" => extended::quantile(n, reps),
        "normal" | "exponential" | "poisson" | "categorical" => {
            extended::distributions(&operation, reps)
        }
        _ => panic!("unknown math benchmark"),
    };
    println!("{}", checksum.to_bits());
}
