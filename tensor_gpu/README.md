# hirsel.ai/tensor_gpu

The executor takes a checked tensor graph and an ordered list of output values.
Differentiate and construct optimizer updates with the tensor package before planning.

## Numerical contract

By default the shader builder emits strict binary arithmetic with SPIR-V NoContraction.
Matrix products and reductions visit terms in logical row-major order. Vulkan
[precision rules](https://docs.vulkan.org/spec/latest/appendices/spirvenv.html)
allow implementation-dependent rounding and flushing subnormals. Add, subtract
and multiply round correctly, division allows 2.5 ulps in its normal range,
exp allows 3 + 2|x| ulps, and log allows 3 ulps outside [0.5, 2] and absolute
error below 2^-21 inside. Square root inherits reciprocal inverse square root
(2 ulps for the latter), tanh inherits sinh / cosh. Exceptional *arithmetic*
has no general bitwise promise. Views and extrema move integer words, including
signed zero, infinities and the first NaN. Ties go to the first argument.

`plan_fast_products` permits multiply-add contraction in matrix products.
It retains the same input precision, term order and reduction shaders.
`plan`, `training_plan` and `lower` always use strict arithmetic. For a dot
product of length k with round-to-nearest binary32 and no overflow or
underflow, the absolute rounding error is bounded by
`(2k / (2^24 - 2k)) * sum(abs(a[i] * b[i]))`. This counts up to two
roundings per term and includes implementations that leave the operations
separate. The law checks this bound against a binary64 sum.

The comparison laws fix their budgets in advance. Exact probes include masks,
views over exact inputs, integer and exactly representable dyadic workloads.
For small finite randomized paths allow (1 + |CPU|) times 2^-23 times the
sum of 32 per operation and one per accumulated term along the longest path.
The per-operation allowance includes two exponentials, sum/difference and
division for bounded tanh inputs and CPU rounding. This is a regression bound
for these inputs. It does not bound conditioning near singularities.

For ten digit batches use 0.0005 (1 + |CPU|) for loss and absolute 0.0001 for
each parameter. The loss budget allows about 4200 roundings on long paths.
The parameter margin accounts for ten updates at rate 0.003 and the sensitivity
of Adam normalization. After 20 epochs require accuracy within one percentage
point of 1730/1797. These criteria do not guarantee arbitrary training trajectories.

## Execution

Use `plan(f, graph, outputs, Config(require_gpu: true, timeout_ns: 0))` with
the gfx foreign grant. Call `feed(mut p, name, data)` for each live input,
then `run(mut p, clock)`. Only `output(mut p, clock, index)` transfers a result
back. A feed ends the preceding output lifetime. Before the first run,
`carry(mut p, name, index)` connects an equal-shaped dense computed output
to an input. Subsequent runs exchange device bindings, unless a fresh feed
overrides that step. `lower` exposes the live dispatches and dependencies.
Enable `profile` to collect per-dispatch timestamp `samples` and the sum of
compute submission intervals (`compute_ns`) on supporting devices.

Each run keeps staging copies with the first dispatch submission when the
bounded batch permits it. Normal execution has no artificial 32-dispatch cut,
while profiled execution retains the cut for its 64 timestamp slots. The first
requested output is copied into the readback buffer in the final submission,
so the usual loss read does not submit a second command stream.

The plan checks complete strided spans, immutable index tables (checked by
the graph), 32-bit coordinates and device limits. Workgroups use
64 lanes except for small outputs with long contractions, which use eight
on both Vulkan and Metal. The device-independent `lower` uses the same
dimensions. Matrix products stage a panel of
each operand in shared memory, at most 256 rows or columns by 16 terms, and
each lane accumulates 1 to 32 independent cells, more for larger outputs. A
panel pass covers at most 8192 terms, and one group transfers at most about a
million words. Products with few outputs or a single output row and at least
512 terms skip the panels. They and ordered reductions use at most 65536
sequential terms per dispatch. Matrix contractions and sums along a single
non-broadcast axis can continue in later dispatches up to 131072 terms. A
later pass resumes from the stored accumulator in the original order. Empty outputs
skip dispatch. Fold visits patch positions for one channel and image.
Large layouts or longer loops are refused. Submission sizes adapt to completed
wall times. There is no universal driver reset deadline. A zero timeout selects
five seconds. A timeout or failed submission invalidates the plan. A timeout
does not cancel submitted work. The gfx context drains on destruction.

The law fixture selects a **software device** by default. For hardware, bind
the device fixture to a directory with a file named `mode` containing exactly
`gpu` (no newline). This requires a hardware adapter through FLAG_GPU_REQUIRED.
The laws report the selected adapter, generate Metal source, and emit the
SPIR-V for validation. The macOS job requires
a Metal adapter and calls the same laws from a program with a read-only
directory. Darwin test fixtures cannot supply this directory on the CI seed.

For training, call `training_plan(f, graph, updates, observations, config)`
with the result of `tensor.updates`. It connects each parameter, velocity
and moment, initializes the optimizer state and supplies the tensor package's
bias corrections on each run. After the observations, the output indices
follow `tensor.connections(updates)` order. Reading them is optional.

Each `run` is one ordered training step. A caller that defers observation
feeds and runs each step normally, then reads the requested loss at its chosen
interval.

The fixture for the digit law also needs the example's `optdigits.bin`.
Bind `device=examples/tensor_train` to run the ten-batch comparison on
software Vulkan. For a full run, copy that file into a fixture directory and
write `software-full` or `gpu` to `mode` without a newline. Both settings train
for 20 epochs and evaluate on the selected device. Steps 1–10 compare losses
and all parameters to the CPU, and steps 11–20 collect device timestamps where supported.

## Measuring generated kernels

The [tensor benchmark](bench/README.md) runs CPU and GPU plans on the same
inputs. It checks every output against an integer reference and times setup,
first use, repeated dispatch, readback and a separate device timestamp.
It covers the 255, 256 and 257 row boundaries for 520-term reductions and
matrix products with one or four output columns.

## Reference measurements

These device medians were measured on 2026-12-29 on an Intel UHD 770 with Mesa
26.2.4 across 11 interleaved rounds. Values are microseconds per operation.
`tensor_gpu` is this revision, `ggml` is ggml Vulkan, and `Burn` is Burn Vulkan.

| row | tensor_gpu | ggml | Burn |
| --- | ---: | ---: | ---: |
| train 128, batch 1 | 1573.073 | 4043.930 | 3120.000 |
| train 128, batch 32 | 781.938 | 2219.975 | 1412.657 |
| train 512, batch 32 | 2383.916 | 8136.435 | 5434.427 |
| train 2048, batch 32 | 9363.742 | 37018.700 | 18975.728 |
| matmul 128 | 78.177 | 83.645 | 254.844 |
| matmul 256 | 336.250 | 278.072 | 600.000 |
| matmul 512 | 1291.224 | 1136.145 | 2286.302 |
| chain 128 | 7.552 | 65.519 | 8.281 |
| first-axis sum 128 | 29.115 | 48.437 | 20.209 |
| last-axis sum 128 | 12.917 | 29.062 | 15.782 |
