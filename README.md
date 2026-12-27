# Hirsel math

`hirsel.ai/math@1` provides double-precision geometry, linear algebra,
Fourier transforms, statistics, and probability distributions, plus single-precision
dense kernels and GPT-2 training. It uses only
`std@1` and binds with `authority: []`. CI runs it on the qualified Hirsel release.
The packed package's authority audit reports `pure`.

```hirsel
let x = math.vec3.new(1.0, 0.0, 0.0)
let y = math.vec3.new(0.0, 1.0, 0.0)
let z = math.vec3.cross(x, y)
```

| Module | Contents |
| --- | --- |
| `vec2`, `vec3`, `vec4` | Vector arithmetic, normalization, and geometric products |
| `mat2`, `mat3`, `mat4` | Fixed-size matrices, inversion, rotations, and camera transforms |
| `quat`, `aabb2`, `aabb3` | Hamilton quaternions, interpolation, and axis-aligned bounds |
| `rtree` | Mutable spatial index for closed rectangles and nearest-neighbor queries |
| `matrix` | Dense row-major matrices, blocked multiplication, LU, Cholesky, and Householder QR |
| `fft` | Reusable complex and real FFT plans for power-of-two and arbitrary lengths |
| `stats` | Mergeable moments, correlation, least-squares fits, selection, and quantiles |
| `dist` | Uniform, normal, exponential, Bernoulli, binomial, Poisson, and categorical distributions |
| `dense_f32` | Single-precision row-major products, transposed products, column sums, and row softmax over offsets |
| `elementary_f32` | Single-precision `exp` and `ln` that equal x86-64 glibc on every input |
| `gpt2` | GPT-2 checkpoint loading, forward pass, cross-entropy loss, backward pass, and AdamW |

Geometry uses right-handed coordinates, column vectors, column-major fixed-size
matrices, radians, and a clip depth of 0 to 1. FFTs use separate real and imaginary
lists. The forward transform is unscaled and the inverse scales by `1/n`.
A plan owns its scratch and can perform every transform under a zero-byte bound.

Shape and index violations raise checked failures. Singular and indefinite
factorizations, deficient rank in least squares, and invalid distribution
parameters return errors. `matrix.allocation_bytes` gives the logical allocation
for a dense matrix. `fft.plan_bytes` gives the plan's allocation. Distribution
sampling takes a caller-owned `std.rand.Pcg` state.

## Spatial queries

```hirsel
let mut index = math.rtree.new()
let p = math.vec2.new(1.0, 2.0)
let r = option.unwrap(math.rtree.rect(math.vec2.zero(), p))
math.rtree.insert(mut index, r, 42)
let hits = math.rtree.query_rect(index, r)
let nearest = option.unwrap(math.rtree.nearest_k(index, p, 1))
assert(math.rtree.remove(mut index, r, 42))
```

`rect` returns `None` for inverted or nonfinite bounds. Points and segments
are valid. `bounds` recovers the underlying `Aabb2`. The tree stores one
entry per insertion, including duplicates. `len` counts entries and `remove`
deletes one exact rectangle and ID pair. Intersection includes edge and
corner contact. Results are in traversal order. Nearest queries return up to
`k` IDs by Euclidean distance to the rectangle, then by ascending ID. A
nonfinite query point returns `None`.

## Single-precision training

`dense_f32` works on flat `List[f32]` buffers addressed by offset, so a caller can keep
every tensor of a model in one allocation. Each output element sums its products serially in
ascending index order, as a plain C loop does without floating-point contraction. The
products copy the right operand into column panels of eight in a caller's scratch list of
`panel_len(k, n)` values, then update six rows of a panel at a time.

`gpt2` reads a version 3 checkpoint from [llm.c](https://github.com/karpathy/llm.c) and runs
its training step. `prepare` fixes the batch shape and a worker count and allocates the
buffers. With one worker, `forward`, `zero_grad`, `backward` and `update` allocate nothing.
With more, the batch rows are split into up to that many slices, and each slice runs the
forward pass and the input gradients in a helper unit. Each worker then owns a range of rows
of every parameter block. It sums the weight gradients of all slices in batch order and
applies AdamW to its rows, so no sum is split and every worker count gives the same bits.
Those steps move the slices into units and rebuild one shared copy of the weights each
step. On an x86-64 CPU with FMA the logits, losses, gradients, parameters and moments are
bit-equal to llm.c's `train_gpt2.c` at f1e2ace built with `-ffp-contract=off` and linked
against glibc 2.43. glibc chooses its `expf` by CPU, and on CPUs without FMA two inputs
round differently. `read` copies any of these tensors out in llm.c's layout.

```hirsel
let mut model = result.unwrap(math.gpt2.from_checkpoint(raw))
math.gpt2.prepare(mut model, 4, 64, 4)
let opt = math.gpt2.Adam(learning_rate: 1e-4f32, beta1: 0.9f32, beta2: 0.999f32, eps: 1e-8f32, weight_decay: 0.01f32)
for step in 1u32 .. 11 {
    let loss = math.gpt2.forward(mut model, tasks, inputs, targets)
    math.gpt2.zero_grad(mut model)
    math.gpt2.backward(mut model, tasks)
    math.gpt2.update(mut model, tasks, opt, step)
}
let mut params: List[f32] = list.new()
math.gpt2.read(model, math.gpt2.Parameters, mut params)
```

## Build and verify

Install Hirsel 0.5.0 or later, put it on `PATH`, and run these commands
from this checkout.

```sh
hirsel test . --all --frozen --test-timeout 300 -j 2
```

CI packs the library, binds the archive with empty authority in
[the consumer](examples/consumer) with `hirsel add` and checks it with the
[shared consumer tool](https://github.com/hirsel-lang/testing/tree/main/tools/consumer).

`reference_laws.hirsel` checks the solvers, descriptive statistics and
distributions against NumPy, SciPy and mpmath values pinned at fixed inputs, and
`stats_nist_laws.hirsel` checks all eleven NIST StRD linear least squares
datasets.
`elementary_f32_laws.hirsel` checks `exp` and `ln` against glibc 2.43 at range bounds,
subnormals and inputs where a correctly rounded result differs.
`dense_f32_laws.hirsel` checks the three products on shapes that are not multiples of the
tile, against exact integer results.
`accuracy_laws.hirsel` holds distributions and vector lengths to a
limit in units in the last place, including subnormal and near-overflow inputs,
against values computed to at least 120 digits.

The benchmark builds native Hirsel and Rust binaries for x86-64-v2. Run the
measurement script on a single reserved CPU with user-space perf counters
available. It records 60 interleaved pairs per row.

```sh
mkdir -p bench-out
hirsel build tools/bench --release -o bench-out/hirsel-math
python3 tools/bench/ziggurat_tables.py dist/normal_tables.hirsel > bench-out/ziggurat.rs
MATH_ZIG_TABLES="$PWD/bench-out/ziggurat.rs" rustc --edition 2024 -C opt-level=3 -C target-cpu=x86-64-v2 -C codegen-units=1 -C overflow-checks=yes tools/bench/twin.rs -o bench-out/rust-math
python3 tools/bench/measure.py bench-out bench-out/pairs.jsonl
```

See [NOTICES.md](NOTICES.md) for data and algorithm provenance.
