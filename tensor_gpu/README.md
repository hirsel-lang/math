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

Choose the ordered graph values at plan creation. Feed each live input by
name. Each call to `run` takes the indices to return for that step. For
example, for a graph with a parameter named `"state"` and three outputs,

```hirsel
let mut p = gpu.plan(f, graph, [next, loss, logits], gpu.Config(require_gpu: true, timeout_ns: 0))?
gpu.carry(mut p, "state", 0)?
gpu.feed(mut p, "state", initial)?
let resident = gpu.run(mut p, clock, [])?
assert(gpu.transfers(resident).download_bytes == 0)
let batch = gpu.run_steps(mut p, clock, 16, [2, 0])?
let logits = gpu.output(p, batch, 2)?
let state = gpu.output(p, batch, 0)?
```

The first step downloads zero bytes. The second call advances the graph
16 more times on the device and returns only the requested outputs of step
17. Each step reads the previous `next` through the `state` input. A fresh
feed overrides this exchange for the first step of a call. Other inputs
retain their values. Set up each carry before running, using an equal-shaped
dense computed output. Use `run` for one step, for example when supplying
different inputs or observing results on every step.

`run_steps` checks that the step count is positive and fits the remaining
generation range. Both calls validate the complete selection before any
submission. Repeated or out-of-range indices fail without advancing the
step. The returned `Results` owns the host lists in `indices(batch)` order.
`output` borrows
one by its original plan index, with no transfer or submission. It rejects
unrequested indices and results belonging to another plan, a previous run,
or a plan that has since received a feed or failed during execution.
A zero-length output is a valid, empty list. To retain the entire ordered
batch across steps, call `into_values(p, take batch)` while it is current.
This moves out the host lists without copying their contents.

Input copies share the first dispatch submission when they fit. Requested
copies share the last dispatch submission, including a barrier before the
copies. A readback chunk holds at most 4 MiB and 8 KiB of copy commands.
The executor waits for completion, then uses Gfx's bounded binary32
transfer into each final list at the corresponding word offset. It reuses
the readback buffer only after collecting the entire chunk. A plan with no
uploads, dispatches or nonempty reads submits nothing. `transfers(batch)` reports the final generation and the total
submissions, upload bytes, download bytes and download chunks for the call.

The encoder reuses one schedule, swaps carried buffer slots and inserts a
barrier between steps. Small steps can share one submission and completion
wait. A full 8 KiB command window starts a new submission at the next step
boundary. Work and group limits can split a step. A failure during execution
invalidates the plan even if earlier steps completed.

Adam and AdamW use `tensor.corrections` at each step's absolute generation.
The host ring holds up to 32 pairs of binary32 values (256 bytes), shrinking
to fit the device's storage limit. Each step copies its own eight bytes into
the graph's two scalar inputs. Barriers protect the previous step's reads
and make the new pair visible before the next dispatch. Several steps can
share a submission, and the host reuses the ring after the window completes.
If there are no dispatches, only the final pair needs to reach the device.

`lower` exposes the live dispatches and dependencies. Each dispatch lists
its input buffer IDs in `sources` and every written buffer ID in
`destinations`. The first destination is the root of the expression.
Requested intermediates follow in evaluation order. These IDs are independent
of the output indices passed to `run`. A barrier precedes a dispatch that
reads a pending write.

Elementwise operations use the exact binary32 bits of a one-word constant
directly in the shader. Such operands do not appear in `sources`. A constant
still has a device buffer when it is a requested output or a view or other
operation needs its storage. Scalar inputs retain their bindings.

Single-use elementwise operations can share a dispatch even when the caller
requests an intermediate. Each lane stores its result before reusing it.
All enclosing operations must preserve that output's dense shape. Views,
shared values and broadcasts that would write the same output more than
once keep separate storage. Operations and additional stores together cost
at most 29 units per element, reserving room for the group offset, root
destination and up to one more input than operations in 32 push words.

On supporting devices,
enable `profile` to collect timestamp `samples` for the whole call.
`compute_ns` sums first-to-last dispatch intervals between transfers within
each submission, excluding correction copies. Each sample identifies
its one-based step (`generation`) and zero-based schedule index (`dispatch`).
Split dispatches share these identifiers. Profiling uses two of the 64
timestamp slots per dispatch and submits at most 32 at a time. Sample storage
grows with the number of timed dispatches. With profiling off, the encoder
does not retain intermediate steps or their results.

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
bias corrections on each step. After the observations, the output indices
follow `tensor.connections(updates)` order. Reading them is optional.
Each `run` is one ordered training step. Pass `[]` between observations,
`[0]` on a loss step, or a selection containing the parameter indices
when exporting a trained model.

The `resident_steps` law compares Adam and AdamW bit for bit with repeated
one-step GPU calls. On a 65-element parameter it checks both moments, the
parameter before and after the update, and the two final corrections. It
requires fewer submissions for 33 steps, tests a replacement feed and
one-group dispatch splits, and crosses a staging window ending at the last
representable generation. With an input gradient, AdamW writes the parameter
and both moments in one dispatch. The `fused_outputs` law checks every
result bit against the CPU for scalar lanes, four-word lanes and each tail
length, including a split at the push-word limit.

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
matrix products with one or four output columns. Its `sequence` mode
times creation through 64 changing inputs on GPU, single-thread CPU and
parallel CPU, with persistent weights and an optional carried state.

## Reference measurements

These device medians were measured on 2026-12-29 on an Intel UHD 770 with Mesa
26.2.4 across 11 interleaved rounds. Values are microseconds per operation.
The measurements predate explicit output selection. `ggml` and `Burn` used Vulkan.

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
