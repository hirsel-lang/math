# Hirsel math

`hirsel.ai/math@1` provides double-precision geometry, linear algebra,
Fourier transforms, statistics, and probability distributions. It uses only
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
