# Generated tensor kernel benchmark

Run from the math workspace on a machine with GPU timestamp support.

```sh
hirsel test tensor_gpu/bench --frozen --exact local/tensor_gpu_bench@1/main/geometry_and_answers
hirsel build tensor_gpu/bench --release --frozen -o tensor-bench
./tensor-bench gpu > tensor-results.csv
./tensor-bench gpu crossover > tensor-crossover.csv
```

The program declares its arguments, output, clock and gfx grants. The
`gpu` argument requires hardware. Pass `software` with a software Vulkan
driver selected to measure a CPU adapter. The first output line identifies
the adapter. The remaining lines are CSV, with times in nanoseconds.

Each of eleven rounds rotates the shapes and alternates CPU and GPU order
for each shape. The default suite covers nine shapes.
The input has 255, 256 or 257 rows and 520 terms per row. Zero `columns`
means a row sum. One or four columns means multiplication by a 520-row
weight matrix. The one-column product uses eight lanes. At 256 rows the
four-column product switches to 64-lane panels and the row sum starts using
shared storage. `gpu.lower` reports the emitted layout and group count.

The optional `crossover` sweep keeps all nine and adds 17 products with the
same 520 terms. Square outputs range from 32 to 768 on a side. The two
odd rectangular outputs exercise panel tails. Four-column outputs extend
to 8,192 rows. Compare 4,096 × 4, 128 × 128 and 4 × 4,096 to hold the
number of multiply-adds and result bytes constant while changing the
balance between the input and the weights.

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
  Add both sums before dividing to compare resident inputs through a host
  result. `gpu_submissions_sum` counts submissions across those 16 runs.
* `device` measures one extra profiled GPU run using device timestamps around
  compute. This is separate from the host wall times. Take medians across
  rounds for each shape, combining related intervals before aggregation.
* `changed` times one replacement of the full input with its rows reversed,
  followed by execution and conversion to a host output. The plan and any
  weights stay resident. Reversal happens before timing. Row sums and
  products must return the original reference rows in reverse order.
