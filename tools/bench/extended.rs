use crate::{Aligned, canon, data, sample};
use std::f64::consts::{PI, TAU};

fn complex_mul(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

struct Split {
    re: Aligned,
    im: Aligned,
}

impl Split {
    fn zeros(n: usize) -> Self {
        Self {
            re: Aligned::zeros(n),
            im: Aligned::zeros(n),
        }
    }

    fn set(&mut self, i: usize, v: (f64, f64)) {
        self.re[i] = canon(v.0);
        self.im[i] = canon(v.1);
    }

    fn get(&self, i: usize) -> (f64, f64) {
        (self.re[i], self.im[i])
    }
}

fn unit_root(n: usize, k: usize) -> (f64, f64) {
    if k == 0 {
        return (1.0, 0.0);
    }
    let quarter = n / 4;
    let offset = k % quarter;
    let swapped = offset > quarter / 2;
    let octant = if swapped { quarter - offset } else { offset };
    let (sine, cosine) = (TAU * (octant as f64 / n as f64)).sin_cos();
    let (c, s) = if swapped {
        (sine, cosine)
    } else {
        (cosine, sine)
    };
    match k / quarter {
        0 => (c, -s),
        1 => (-s, -c),
        2 => (-c, s),
        _ => (s, c),
    }
}

fn radix_forward(roots: &Split, table_n: usize, n: usize, x: &mut Split) {
    if n <= 1 {
        return;
    }
    let mut reverse = 0;
    for i in 1..n {
        let mut bit = n / 2;
        while reverse & bit != 0 {
            reverse ^= bit;
            bit /= 2;
        }
        reverse ^= bit;
        if i < reverse {
            x.re.swap(i, reverse);
            x.im.swap(i, reverse);
        }
    }
    let mut width = 1;
    if n.ilog2() % 2 != 0 {
        for base in (0..n).step_by(2) {
            let (ar, ai) = x.get(base);
            let (br, bi) = x.get(base + 1);
            x.set(base, (ar + br, ai + bi));
            x.set(base + 1, (ar - br, ai - bi));
        }
        width = 2;
    }
    while width < n {
        let step = table_n / (4 * width);
        for base in (0..n).step_by(4 * width) {
            for j in 0..width {
                radix_four(x, base + j, width, roots, j * step);
            }
        }
        width *= 4;
    }
}

fn radix_four(x: &mut Split, k: usize, width: usize, roots: &Split, tw: usize) {
    let b = k + width;
    let c = b + width;
    let d = c + width;
    let first = roots.get(2 * tw);
    let (br, bi) = complex_mul(x.get(b), first);
    let (dr, di) = complex_mul(x.get(d), first);
    let (ar, ai) = x.get(k);
    let (cr, ci) = x.get(c);
    let second = roots.get(tw);
    let (sum_r, sum_i) = complex_mul((cr + dr, ci + di), second);
    let (diff_r, diff_i) = complex_mul((cr - dr, ci - di), (second.1, -second.0));
    x.set(k, (ar + br + sum_r, ai + bi + sum_i));
    x.set(b, (ar - br + diff_r, ai - bi + diff_i));
    x.set(c, (ar + br - sum_r, ai + bi - sum_i));
    x.set(d, (ar - br - diff_r, ai - bi - diff_i));
}

struct Fft {
    n: usize,
    m: usize,
    twiddles: Split,
    chirp: Split,
    kernel: Split,
    work: Split,
}

impl Fft {
    fn new(n: usize) -> Self {
        let m = if n.is_power_of_two() {
            n
        } else {
            (2 * n - 1).next_power_of_two()
        };
        let mut twiddles = Split::zeros(m / 2);
        for k in 0..m / 2 {
            twiddles.set(k, unit_root(m, k));
        }
        let mut chirp = Split::zeros(if n == m { 0 } else { n });
        let mut kernel = Split::zeros(if n == m { 0 } else { m });
        let work = Split::zeros(if n == m { 0 } else { m });
        if n != m {
            kernel.re[0] = 1.0;
            chirp.re[0] = 1.0;
            let mut square = 0;
            for j in 1..n {
                square = (square + 2 * j - 1) % (2 * n);
                let (s, c) = (PI * (square as f64 / n as f64)).sin_cos();
                chirp.set(j, (c, -s));
                kernel.set(j, (c, s));
                kernel.set(m - j, (c, s));
            }
            radix_forward(&twiddles, m, m, &mut kernel);
        }
        Self {
            n,
            m,
            twiddles,
            chirp,
            kernel,
            work,
        }
    }

    fn forward(&mut self, x: &mut Split) {
        let Self {
            n,
            m,
            twiddles,
            chirp,
            kernel,
            work,
        } = self;
        let (n, m) = (*n, *m);
        assert_eq!(x.re.len(), n);
        assert_eq!(x.im.len(), n);
        if n == m {
            radix_forward(twiddles, m, n, x);
            return;
        }
        for k in 0..n {
            work.set(k, complex_mul(x.get(k), chirp.get(k)));
        }
        work.re[n..].fill(0.0);
        work.im[n..].fill(0.0);
        radix_forward(twiddles, m, m, work);
        for k in 0..m {
            let (r, i) = complex_mul(work.get(k), kernel.get(k));
            work.set(k, (r, -i));
        }
        radix_forward(twiddles, m, m, work);
        let factor = 1.0 / m as f64;
        for k in 0..n {
            x.set(
                k,
                complex_mul((work.re[k] * factor, -work.im[k] * factor), chirp.get(k)),
            );
        }
    }
}

pub fn fft(n: usize, reps: usize) -> f64 {
    let mut plan = Fft::new(n);
    let mut input = data(n, 0);
    let imag_input = data(n, 1);
    let mut x = Split {
        re: data(n, 2),
        im: data(n, 3),
    };
    let mut checksum = 0.0;
    for i in 0..reps {
        input[0] = sample(i, 4);
        x.re.copy_from_slice(&input);
        x.im.copy_from_slice(&imag_input);
        plan.forward(&mut x);
        checksum += x.re[n / 3] + x.im[n / 3];
    }
    checksum
}

type V4 = [f64; 4];
type M4 = [V4; 4];

fn mul_vec(m: M4, v: V4) -> V4 {
    std::array::from_fn(|i| {
        canon(((m[0][i] * v[0] + m[1][i] * v[1]) + m[2][i] * v[2]) + m[3][i] * v[3])
    })
}

fn transpose(m: M4) -> M4 {
    std::array::from_fn(|i| std::array::from_fn(|j| m[j][i]))
}

fn cofactors([ax, ay, az, aw]: V4, [bx, by, bz, bw]: V4, [cx, cy, cz, cw]: V4) -> V4 {
    let xy = bx * cy - by * cx;
    let xz = bx * cz - bz * cx;
    let xw = bx * cw - bw * cx;
    let yz = by * cz - bz * cy;
    let yw = by * cw - bw * cy;
    let zw = bz * cw - bw * cz;
    [
        ay * zw - az * yw + aw * yz,
        -ax * zw + az * xw - aw * xz,
        ax * yw - ay * xw + aw * xy,
        -ax * yz + ay * xz - az * xy,
    ]
}

fn dot4(a: V4, b: V4) -> f64 {
    ((a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]) + a[3] * b[3]
}

fn sum4(a: V4) -> f64 {
    ((a[0] + a[1]) + a[2]) + a[3]
}

fn inverse([x, y, z, w]: M4) -> M4 {
    let c0 = cofactors(y, z, w);
    let determinant = dot4(x, c0);
    assert!(determinant.is_finite() && determinant != 0.0);
    transpose(
        [
            c0,
            cofactors(x, w, z),
            cofactors(x, y, w),
            cofactors(x, z, y),
        ]
        .map(|column| column.map(|value| canon(value / determinant))),
    )
}

fn geometry_inputs(salt: usize) -> Vec<M4> {
    (0..64)
        .map(|i| {
            std::array::from_fn(|column| {
                std::array::from_fn(|row| {
                    let value = sample(i * 16 + column * 4 + row, salt);
                    if row == column { 4.0 + value } else { value }
                })
            })
        })
        .collect()
}

pub fn mat4_mul(reps: usize) -> f64 {
    let a = geometry_inputs(1);
    let b = geometry_inputs(2);
    let mut checksum = 0.0;
    for i in 0..reps {
        let j = i % 64;
        checksum += sum4(b[j].map(|v| sum4(mul_vec(a[j], v))));
    }
    checksum
}

pub fn mat4_inverse(reps: usize) -> f64 {
    let a = geometry_inputs(1);
    let mut checksum = 0.0;
    for i in 0..reps {
        checksum += sum4(inverse(a[i % 64]).map(sum4));
    }
    checksum
}

pub fn transform_point(reps: usize) -> f64 {
    let a = geometry_inputs(1);
    let mut checksum = 0.0;
    for i in 0..reps {
        let p = mul_vec(a[i % 64], [0.25, sample(i, 4), -1.0, 1.0]);
        checksum += p[0] + p[1] + p[2];
    }
    checksum
}

fn interpolate_quat(a: V4, mut b: V4, t: f64) -> V4 {
    let cosine = dot4(a, b);
    let distance = cosine.abs();
    if cosine < 0.0 {
        b = b.map(|v| -v);
    }
    if distance > 0.9995 {
        let v = std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t);
        let size = dot4(v, v).sqrt();
        return v.map(|x| canon(x / size));
    }
    let sine = ((1.0 - distance) * (1.0 + distance)).sqrt();
    let angle = sine.atan2(distance);
    let start_weight = ((1.0 - t) * angle).sin() / sine;
    let end_weight = (t * angle).sin() / sine;
    std::array::from_fn(|i| canon(start_weight * a[i] + end_weight * b[i]))
}

pub fn slerp(reps: usize) -> f64 {
    let (sa, ca) = 0.35_f64.sin_cos();
    let (sb, cb) = 0.7_f64.sin_cos();
    let a = [sa, 0.0, 0.0, ca];
    let b = [0.0, sb, 0.0, cb];
    let mut checksum = 0.0;
    for i in 0..reps {
        let t = sample(i, 4) * 0.5 + 0.5;
        checksum += sum4(interpolate_quat(a, b, t));
    }
    checksum
}

pub fn moments(n: usize, reps: usize) -> f64 {
    let xs = data(n, 4);
    let mut checksum = 0.0;
    for run in 0..reps {
        let origin = sample(run, 0);
        let (mut offset, mut m2, mut m3, mut m4) = (0.0, 0.0, 0.0, 0.0);
        let (mut lo, mut hi) = (origin, origin);
        for (i, &x) in xs.iter().enumerate() {
            let previous = (i + 1) as f64;
            let n = (i + 2) as f64;
            let delta = (x - origin) - offset;
            let step = delta / n;
            let square = step * step;
            let term = delta * step * previous;
            m4 += term * square * (n * (n - 3.0) + 3.0) + 6.0 * square * m2 - 4.0 * step * m3;
            m3 += term * step * (n - 2.0) - 3.0 * step * m2;
            m2 += term;
            offset += step;
            lo = if lo.is_nan() || lo < x { lo } else { x };
            hi = if hi.is_nan() || hi > x { hi } else { x };
        }
        std::hint::black_box((lo, hi));
        let n = (n + 1) as f64;
        let skewness = (m3 / m2) * (n.sqrt() / m2.sqrt());
        let kurtosis = (m4 / m2) * (n / m2) - 3.0;
        checksum += origin + offset + m2 / (n - 1.0) + skewness + kurtosis;
    }
    checksum
}

fn sift_down(x: &mut [f64], start: usize, size: usize) {
    let mut parent = start;
    while parent < size / 2 {
        let left = 2 * parent + 1;
        let right = left + 1;
        let child = if right < size && x[left] < x[right] {
            right
        } else {
            left
        };
        if x[parent] >= x[child] {
            break;
        }
        x.swap(parent, child);
        parent = child;
    }
}

fn heap_sort(x: &mut [f64]) {
    for start in (0..x.len() / 2).rev() {
        sift_down(x, start, x.len());
    }
    for end in (1..x.len()).rev() {
        x.swap(0, end);
        sift_down(x, 0, end);
    }
}

fn select(x: &mut [f64], k: usize) -> f64 {
    let (mut lo, mut hi) = (0, x.len());
    let mut depth = 2 * hi.ilog2();
    while hi - lo > 1 {
        if depth == 0 {
            heap_sort(&mut x[lo..hi]);
            break;
        }
        depth -= 1;
        let (a, b, c) = (x[lo], x[lo + (hi - lo) / 2], x[hi - 1]);
        let pivot = a.min(c).max(a.max(c).min(b));
        let (mut low_end, mut high_start, mut i) = (lo, hi, lo);
        while i < high_start {
            if x[i] < pivot {
                x.swap(i, low_end);
                low_end += 1;
                i += 1;
            } else if x[i] > pivot {
                high_start -= 1;
                x.swap(i, high_start);
            } else {
                i += 1;
            }
        }
        if k < low_end {
            hi = low_end;
        } else if k >= high_start {
            lo = high_start;
        } else {
            break;
        }
    }
    x[k]
}

pub fn quantile(n: usize, reps: usize) -> f64 {
    let mut rng = Pcg::new(4048, 41);
    let mut inputs = data(n, 4);
    let mut work = data(n, 0);
    for x in inputs.iter_mut() {
        *x = rng.uniform();
    }
    let mut checksum = 0.0;
    for i in 0..reps {
        work.copy_from_slice(&inputs);
        work[0] = sample(i, 0);
        if work.iter().any(|x| x.is_nan()) {
            checksum = f64::NAN;
            continue;
        }
        let rank = 0.35 * (n - 1) as f64;
        let k = rank as usize;
        let fraction = rank - rank.floor();
        let lower = select(&mut work, k);
        let result = if fraction == 0.0 {
            lower
        } else {
            let upper = work[k + 1..].iter().copied().reduce(f64::min).unwrap();
            if lower == upper
                || lower.is_finite() && upper.is_finite() && (lower < 0.0) == (upper < 0.0)
            {
                lower + fraction * (upper - lower)
            } else {
                (1.0 - fraction) * lower + fraction * upper
            }
        };
        checksum += result;
    }
    checksum
}

struct Pcg(u128);

impl Pcg {
    fn new(hi: u64, lo: u64) -> Self {
        Self((u128::from(hi) << 64) | u128::from(lo))
    }

    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(0x2360ed051fc65da44385df649fccf645)
            .wrapping_add(0x5851f42d4c957f2d14057b7ef767814f);
        let hi = (self.0 >> 64) as u64;
        let lo = self.0 as u64;
        let mixed = (hi ^ (hi >> 32)).wrapping_mul(0xda942042e4dd58b5);
        (mixed ^ (mixed >> 48)).wrapping_mul(lo | 1)
    }

    fn uniform(&mut self) -> f64 {
        (self.next() & 0x001f_ffff_ffff_ffff) as f64 / 9007199254740992.0
    }

    fn open_unit(&mut self) -> f64 {
        ((self.next() >> 12) as f64 + 0.5) * f64::EPSILON
    }

    fn below(&mut self, n: u64) -> u64 {
        assert_ne!(n, 0);
        if n.is_power_of_two() {
            return self.next() & (n - 1);
        }
        loop {
            let wide = u128::from(self.next()) * u128::from(n);
            if wide as u64 >= n.wrapping_neg() % n {
                return (wide >> 64) as u64;
            }
        }
    }
}

include!(env!("MATH_ZIG_TABLES"));

fn standard_normal(rng: &mut Pcg) -> f64 {
    loop {
        let bits = rng.next();
        let layer = (bits & 255) as usize;
        let u = f64::from_bits((bits >> 12) | 0x4000_0000_0000_0000) - 3.0;
        let x = u * ZIG_NORM_X[layer];
        if x.abs() < ZIG_NORM_X[layer + 1] {
            return x;
        }
        if layer == 0 {
            loop {
                let x = -rng.open_unit().ln() / ZIG_NORM_R;
                let y = -rng.open_unit().ln();
                if 2.0 * y >= x * x {
                    return if u < 0.0 {
                        -(x + ZIG_NORM_R)
                    } else {
                        x + ZIG_NORM_R
                    };
                }
            }
        }
        let y = ZIG_NORM_F[layer] + (ZIG_NORM_F[layer + 1] - ZIG_NORM_F[layer]) * rng.uniform();
        if y < ((-0.5 * x) * x).exp() {
            return x;
        }
    }
}

fn deviance(x: f64, target: f64) -> f64 {
    if x == 0.0 {
        return target;
    }
    let midpoint = 0.5 * x + 0.5 * target;
    if (x - target).abs() < 0.2 * midpoint {
        let v = (0.5 * x - 0.5 * target) / midpoint;
        let square = v * v;
        let mut term = 2.0 * (x * v);
        let mut sum = (x - target) * v;
        let mut denominator = 3.0;
        loop {
            term *= square;
            let next = sum + term / denominator;
            if next == sum {
                return sum;
            }
            sum = next;
            denominator += 2.0;
        }
    }
    x * (x.ln() - target.ln()) + target - x
}

const LOG_SQRT_2PI: f64 = 0.9189385332046728;

fn stirling_error(n: f64) -> f64 {
    if n < 16.0 {
        let mut factorial = 1.0_f64;
        for k in 1..=n as usize {
            factorial *= k as f64;
        }
        return factorial.ln() - ((n + 0.5) * n.ln() - n + LOG_SQRT_2PI);
    }
    let square = 1.0 / (n * n);
    (1.0 / 12.0
        + square
            * (-1.0 / 360.0
                + square
                    * (1.0 / 1260.0
                        + square
                            * (-1.0 / 1680.0
                                + square * (1.0 / 1188.0 - square * 691.0 / 360360.0)))))
        / n
}

fn poisson(rng: &mut Pcg) -> u64 {
    let rate = 100.0_f64;
    let b = 0.931 + 2.53 * rate.sqrt();
    let a = -0.059 + 0.02483 * b;
    let inverse_alpha = 1.1239 + 1.1328 / (b - 3.4);
    let quick_v = 0.9277 - 3.6224 / (b - 2.0);
    loop {
        let u = rng.open_unit() - 0.5;
        let v = rng.open_unit();
        let us = 0.5 - u.abs();
        let proposal = ((2.0 * a / us + b) * u + rate + 0.43).floor();
        if proposal < 0.0 || (us < 0.013 && v > us) {
            continue;
        }
        assert!(proposal < u64::MAX as f64);
        if us >= 0.07 && v <= quick_v {
            return proposal as u64;
        }
        let log_mass = if proposal == 0.0 {
            -rate
        } else {
            -deviance(proposal, rate)
                - 0.5 * proposal.ln()
                - LOG_SQRT_2PI
                - stirling_error(proposal)
        };
        if (v * inverse_alpha / (a / (us * us) + b)).ln() <= log_mass {
            return proposal as u64;
        }
    }
}

fn alias(weights: [f64; 4]) -> ([f64; 4], [usize; 4]) {
    let largest = weights.into_iter().reduce(f64::max).unwrap();
    let mut total = 0.0;
    let mut roundoff = 0.0;
    for weight in weights {
        let term = weight / largest - roundoff;
        let next = total + term;
        roundoff = (next - total) - term;
        total = next;
    }
    let scale = 4.0 / total;
    let mut cutoff = weights.map(|weight| (weight / largest) * scale);
    let mut aliases = [0, 1, 2, 3];
    let mut small = Vec::with_capacity(4);
    let mut large = Vec::with_capacity(4);
    for (i, &value) in cutoff.iter().enumerate() {
        if value < 1.0 {
            small.push(i)
        } else {
            large.push(i)
        }
    }
    while !small.is_empty() && !large.is_empty() {
        let low = small.pop().unwrap();
        let high = large.pop().unwrap();
        aliases[low] = high;
        cutoff[high] = (cutoff[high] - 1.0) + cutoff[low];
        if cutoff[high] < 1.0 {
            small.push(high)
        } else {
            large.push(high)
        }
    }
    for i in small.into_iter().chain(large) {
        cutoff[i] = 1.0;
    }
    (cutoff, aliases)
}

pub fn distributions(op: &str, reps: usize) -> f64 {
    let mut rng = Pcg::new(4048, 41);
    let (cutoff, aliases) = alias([1.0, 2.0, 4.0, 8.0]);
    let mut checksum = 0.0;
    match op {
        "normal" => {
            for _ in 0..reps {
                checksum += -2.0 + 1.5 * standard_normal(&mut rng);
            }
        }
        "exponential" => {
            for _ in 0..reps {
                checksum += -(-rng.uniform()).ln_1p() / 2.0;
            }
        }
        "poisson" => {
            for _ in 0..reps {
                checksum += poisson(&mut rng) as f64;
            }
        }
        "categorical" => {
            for _ in 0..reps {
                let i = rng.below(4) as usize;
                let fraction = rng.uniform();
                checksum += (if fraction < cutoff[i] { i } else { aliases[i] }) as f64;
            }
        }
        _ => unreachable!(),
    }
    checksum
}
