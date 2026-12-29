# hirsel.ai/tensor_gpu

The executor takes a checked tensor graph and an ordered list of output values.
Differentiate and construct optimizer updates with the tensor package before planning.

## Numerical contract

The shader builder emits strict binary arithmetic with SPIR-V NoContraction.
Matrix products and reductions visit terms in logical row-major order. Vulkan
[precision rules](https://docs.vulkan.org/spec/latest/appendices/spirvenv.html)
allow implementation-dependent rounding and flushing subnormals. Add, subtract
and multiply round correctly, division allows 2.5 ulps in its normal range,
exp allows 3 + 2|x| ulps, and log allows 3 ulps outside [0.5, 2] and absolute
error below 2^-21 inside. Square root inherits reciprocal inverse square root
(2 ulps for the latter), tanh inherits sinh / cosh. Exceptional *arithmetic*
has no general bitwise promise. Views and extrema move integer words, including
signed zero, infinities and the first NaN. Ties go to the first argument.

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
the graph), 32-bit coordinates and device limits. A workgroup uses 64 lanes,
at most two arrays of 64 words and at most 65536 sequential terms per
dispatch. Matrix contractions and sums along a single non-broadcast axis
can continue in a second dispatch up to 131072 terms. The second pass
resumes from the first accumulator in the original order. Empty outputs
skip dispatch. Fold visits patch positions for one channel and image.
Large layouts or longer loops are refused. Submission sizes adapt to completed
wall times. There is no universal driver reset deadline. A zero timeout selects
five seconds. A timeout or failed submission invalidates the plan. A timeout
does not cancel submitted work. The gfx context drains on destruction.

The law fixture selects a **software device** by default. For hardware, bind
the device fixture to a directory with a file named `mode` containing exactly
`gpu` (no newline). This requires a hardware adapter through FLAG_GPU_REQUIRED.
The laws report the selected adapter, generate Metal source, and emit the
SPIR-V for validation. No native Metal execution is assumed.

For training, call `training_plan(f, graph, updates, observations, config)`
with the result of `tensor.updates`. It connects each parameter, velocity
and moment, initializes the optimizer state and supplies the tensor package's
bias corrections on each run. After the observations, the output indices
follow `tensor.connections(updates)` order. Reading them is optional.

To defer observation, use `training_window` with the same arguments as
`training_plan` followed by a staging page count in 1..32. Pass
`run_steps(mut p, clock, batches)` between one and 32 sets of feeds.
Each set is a list of name and f32 list pairs, applied in order before
one step. The final step supplies the observable loss and state. A
failure during the sequence invalidates the plan, even when some steps
have already run. Ordinary `run` still takes one step.

The page count bounds the number of steps staged together. Each page
reserves the plan's input staging size. Completed groups can reuse pages.
The work budget can shrink a group, and profiling runs each step
separately. A one-page plan accepts a sequence and waits between steps.
Check `submissions` to see the actual number of queue submissions.

The fixture for the digit law also needs the example's `optdigits.bin`.
Bind `device=examples/tensor_train` to run the ten-batch comparison on
software Vulkan. For a full run, copy that file into a fixture directory and
write `software-full` or `gpu` to `mode` without a newline. Both settings train
for 20 epochs and evaluate on the selected device. Steps 1–10 compare losses
and all parameters to the CPU, and steps 11–20 collect device timestamps.
