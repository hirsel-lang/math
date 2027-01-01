# Generated tensor kernel benchmark

Run from the math workspace on a machine with GPU timestamp support.

```sh
hirsel test tensor_gpu/bench --frozen --exact local/tensor_gpu_bench@1/main/geometry_and_answers
hirsel build tensor_gpu/bench --release --frozen -o tensor-bench
./tensor-bench gpu > tensor-results.csv
```

The program declares its arguments, output, clock and gfx grants. The
`gpu` argument requires hardware. Pass `software` with a software Vulkan
driver selected to measure a CPU adapter. The first output line identifies
the adapter. The remaining lines are CSV, with times in nanoseconds.

Each of eleven rounds rotates nine shapes and alternates CPU and GPU order.
The input has 255, 256 or 257 rows and 520 terms per row. Zero `columns`
means a row sum. One or four columns means multiplication by a 520-row
weight matrix. The one-column product uses eight lanes. At 256 rows the
four-column product switches to 64-lane panels and the row sum starts using
shared storage. `gpu.lower` reports the emitted layout and group count.

Inputs change each round. Each value and coefficient is a nonnegative
integer at most 30 and 16 respectively, so even the largest partial sum is
at most 249,600 and exactly representable in binary32. A scalar integer loop
computes each expected value independently of tensor execution. Every
output word is checked on every run. The checksum weights expected entries
by their one-based linear index.

* `plan` measures plan creation from an existing graph. GPU planning
  includes context creation, lowering and pipeline creation. Prior adapter
  selection, layout inspection, data generation and checking are outside
  these intervals. Caches are shared across rounds.
* `feed` measures binding the inputs. `first` measures the first run through
  conversion to a host output, including pending transfers. Add plan, feed
  and first within each sample for the cost through first result.
* Four warmups include that first run. Divide `run_sum` and `read_sum` by 16
  for repeated execution and output conversion respectively. On the GPU,
  `run` includes command encoding, submission, the first output's copy into
  a readback buffer and waiting for completion. `read` converts those bytes
  to the returned list. The CPU also returns an owned list.
* `device` measures one extra profiled GPU run using device timestamps around
  compute. This is separate from the host wall times. Take medians across
  rounds for each shape, combining related intervals before aggregation.
