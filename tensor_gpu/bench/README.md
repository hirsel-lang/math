# Generated tensor kernel benchmark

Run from the math workspace on a machine with GPU timestamp support.

```sh
hirsel test tensor_gpu/bench --frozen --exact local/tensor_gpu_bench@1/main/geometry_and_answers
hirsel test tensor_gpu/bench --frozen --exact local/tensor_gpu_bench@1/main/changing_inputs_and_carry --grant Clock --grant Tasks --grant Cores=4
hirsel build tensor_gpu/bench --release --frozen -o tensor-bench
./tensor-bench gpu > tensor-results.csv
./tensor-bench gpu crossover > tensor-crossover.csv
./tensor-bench gpu sequence > tensor-sequence.csv
```

The program declares arguments, output, clock, gfx, tasks and four cores. The
`gpu` argument requires hardware. Pass `software` with a software Vulkan
driver selected to measure a CPU adapter. The first output line identifies
the adapter. The remaining lines are CSV, with times in nanoseconds.

## Changing inputs with persistent weights

`sequence` compares strict GPU, serial CPU and CPU with up to four workers.
Each shape uses six rounds with all six engine orders. `jobs` records the
number of parts actually spawned. The CPU planner can keep small steps serial.
Use four distinct physical cores and record host load and adapter details.

Each round creates a plan from an existing graph and feeds the weights once.
An input window advances one whole row for each of 64 calls. The `host`
graph requests the product or row sum on every step. The `carry` graph
returns `[next, product, state]`, where `next = state + product`. It carries
`next` back into `state` except when a fresh zero state is fed on steps 1,
9, 17 and so on. Requests rotate through `[1]`, `[0]`, `[]`, `[2, 0]`.
The final pair observes both the incoming and outgoing state.

`elapsed_ns` starts immediately before plan creation and ends after delivery
of all requested owned host lists for that call. It includes setup, feeds,
execution, transfers, waits and retaining the preceding results. `setup_ns`
is the prefix through binding the weights, including carry configuration.
Read `elapsed_ns` directly at steps 1, 2, 4, 8, 16, 32 and 64. Compare
within a shape and mode. Report a crossover only at measured lengths.
Adapter identification, graph creation, oracle preparation, checking and
CSV writes are outside timing. Working caches are shared across rounds.

Every result is checked bitwise after timing against integer products and
their exact carried sums. At most eight 768-term products of factors no
larger than 30 and 16 accumulate before a reset. Their total is at most
2,949,120, exactly representable in binary32. GPU rows additionally check
the generation, upload and download byte counts and the number of bounded
readback chunks, including zero on unobserved steps.

The sequence covers all nine default shapes, the three equal-work products
below, and 768 × 768 outputs with both 520 and 768 terms. The two-output
768 × 768 request crosses the 4 MiB readback boundary.

## Repeated resident inputs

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
  for repeated execution and host access respectively. On the GPU,
  `run` requests `[0]` and includes encoding, submission, waiting and
  conversion to a host list. `read` borrows the result from that batch.
  The CPU produces its owned list during `read`.
  Add both sums before dividing to compare resident inputs through a host
  result. `gpu_submissions_sum` counts submissions across those 16 runs.
* `device` measures one extra profiled GPU run using device timestamps around
  compute. This is separate from the host wall times. Take medians across
  rounds for each shape, combining related intervals before aggregation.
* `changed` times one replacement of the full input with its rows reversed,
  followed by execution and conversion to a host output. The plan and any
  weights stay resident. Reversal happens before timing. Row sums and
  products must return the original reference rows in reverse order.
