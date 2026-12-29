# `hirsel.ai/tensor`

Build a checked FP32 graph, differentiate a scalar loss once for all parameters,
then run the same program for each batch. The CPU plan and other consumers read
the same nodes, including those appended by differentiation.

With the package bound as `tensor`, this computes a dot product and both gradients.

```hirsel
fn step() -> Result[(), String] {
    let mut g = tensor.new()
    let x = tensor.input(mut g, "x", [2])?
    let w = tensor.input(mut g, "w", [2])?
    let y = tensor.binary(mut g, tensor.Mul, x, w)?
    let loss = tensor.reduce(mut g, tensor.Sum, y, [0], false)?
    let d = tensor.gradients(mut g, loss, [x, w])?
    let mut p = tensor.plan(g, [loss, d[0], d[1]])?
    tensor.feed(mut p, "x", [1.0f32, 2.0f32])?
    tensor.feed(mut p, "w", [3.0f32, 4.0f32])?
    tensor.run(mut p)?
    assert(float.eq(tensor.output(p, 0)?[0], 11.0f32))
    assert(float.eq(tensor.output(p, 1)?[0], 3.0f32))
    tensor.feed(mut p, "x", [4.0f32, 5.0f32])?
    tensor.run(mut p)?
    assert(float.eq(tensor.output(p, 0)?[0], 32.0f32))
    assert(float.eq(tensor.output(p, 2)?[1], 5.0f32))
    Ok(())
}
```

## Reading a graph

`new() -> Graph` returns an empty graph. Only checked builders can append.
`nodes(g) -> View[List[Node]] in g` borrows the program in evaluation order.
A `Value` has a graph-local `id: u64`, its zero-based index. Use it only with
the graph that issued it. Each operand precedes its consumer. For example,
`tensor.nodes(g)[y.id].op` above matches `tensor.Zip(tensor.Mul, a, b)` with
`a.id == x.id` and `b.id == w.id`.

A public `Node` has `op: Op`, `shape: Shape` and `storage: Value`. A materialized
node owns its storage (`storage.id` equals its own index). A view points directly
to the owning node. The owner's data are flat and row-major. The address of a
logical coordinate `c` is `offset + sum(c[i] * strides[i])` in **elements** of
that owner's buffer. Offsets and strides already include the entire view chain.
Never apply a parent's offset twice. Zero strides may alias many coordinates.
Treat all inputs and views as read-only during a run.

`Shape` contains `dims` and `strides` of type `List[u64]` and `offset` and
`count` of type `u64`. Axes and indices are zero-based `u64`. Rank is at most
`MAX_RANK = 8`. A scalar has dimensions `[]` and count one. Any zero dimension
makes the count zero and there are no addresses to read. The product of nonzero
extents must fit in 2^61 − 1 elements, as must a padded right matrix panel buffer.
These are arithmetic bounds. The caller still needs memory for the chosen plan.

## Builders and the closed Op enumeration

Each builder below takes `mut g: Graph` first, omitted in the tables, and returns
`Result[Value, String]` except for `scalar`, which returns a `Value` directly.
`x` and `y` are Values. Shape errors include the operation and the operand shapes
or the source and requested dimensions, axes or index range.

| Builder | Public Op | Result |
| --- | --- | --- |
| `input(name, dims)` | `Input(name)` | Unique string name, no data until execution. Parameters and batch data use the same declaration. |
| `constant(dims, take data)` | `Constant(data)` | Exactly `count` row-major `f32` entries. |
| `scalar(v)` | `Constant([v])` | Rank-zero `f32`. Combine with `binary` for scalar arithmetic. |
| `unary(kind, x)` | `Map(kind, x)` | Same dimensions. `Unary` is `Neg`, `Exp`, `Ln` (natural logarithm) `Tanh` or `Sqrt`. |
| `binary(kind, x, y)` | `Zip(kind, x, y)` | `Binary` is `Add`, `Sub`, `Mul` `Div`, `Maximum` or `LeftWins` in operand order, with trailing broadcast. |
| `reduce(kind, x, axes, keep)` | `Reduce(kind, x, axes, keep)` | `Reduction` is `Sum`, `Mean` or `Max`. Remove the listed distinct axes, or replace them with ones when `keep` is true. |
| `first_max(x, axes)` | `FirstMax(x, axes)` | Same dimensions as `x`. One at the first maximum of each reduction group, zero elsewhere. |
| `concat(x, y, a)` | `Concat(x, y, a)` | Join in order along axis `a`, adding its lengths. All other axes must match. |
| `gather(x, a, ids)` | `Gather(x, a, ids)` | Replace extent `a` with `len(ids)`. Position `i` reads source index `ids[i]` on that axis. |
| `index_add(x, a, ids, size)` | `IndexAdd(x, a, ids)` | Start with zeros with extent `a` set to `size`. Add source position `i` to `ids[i]`. One in-range index per source position. |
| `scatter(x, a, lo, hi, step, size)` | `Scatter(x, a, lo, hi, step)` | Zero-filled result with extent `a` set to `size`. Write `x` into the specified slice. Its shape must match the slice exactly. |
| `matmul(x, y)` | `Matmul(x, y)` | `[..., m, k] × [..., k, n] → [..., m, n]`. Both ranks at least two. Broadcast the leading dimensions. A zero contraction gives zeros. |

Trailing broadcast aligns axes from the right, treating missing axes as ones.
Equal lengths survive. An extent of one adopts the other length, including zero.
All other pairs fail. Gather and index-add allow repeats. Their `ids`, and all
axis and dimension lists, are `List[u64]`. The result shape on the node supplies
the target extents for operations that change size.

| View builder | Public Op | Result |
| --- | --- | --- |
| `slice(x, a, lo, hi, step)` | `Slice(x, a, lo, hi, step)` | Select `lo, lo + step, ... < hi` along `a`. Require `lo ≤ hi ≤ extent` and positive step. |
| `permute(x, order)` | `Permute(x, order)` | Result axis `i` is source axis `order[i]`. List each axis once. |
| `expand(x, dims)` | `Expand(x)` | Broadcast to exactly `dims` using zero strides on repeated axes. |
| `reshape(x, dims)` | `Reshape(x)` or `Copy(x)` | Preserve count and logical row-major order. Split or join contiguous stride groups, ignoring singleton axes. Only a reshape crossing a stride break materializes a dense `Copy`. |

`transpose(x, a, b)` permutes two axes. `squeeze(x, a)` removes one singleton
axis and `unsqueeze(x, a)` inserts one, both by reshape. `select(x, a, i)`
takes a one-element slice and squeezes it. `stack(x, y, a)` inserts a new axis
of length two by unsqueezing two equal shapes and concatenating.

## Building layers

All these builders take the same mutable graph and return a checked Value.
The graph contains their primitive operations, so derivatives can be used in
the next layer or differentiated again.

* `Maximum` keeps the left operand at ties and propagates the first NaN.
  `LeftWins` is its 0/1 mask with derivative zero. `relu(x)`, `abs(x)`
  and `clamp(x, low, high)` put the constant first at a boundary, giving
  zero slope there. `sigmoid(x)` uses a shifted two-term softmax.
  `gelu(x)` uses the GPT-2 tanh approximation.
* `softmax(x, axis)` and `log_softmax(x, axis)` subtract the maximum before
  exponentiation. The log form subtracts the log of the sum directly from
  those shifted logits. `cross_entropy(logits, targets)` averages over rows
  of matching nonempty [batch, classes] matrices with one-hot or distribution
  targets. `mse(prediction, target)` averages over all broadcast elements.
* `layer_norm(x, gamma, beta, axes, epsilon)` uses population variance over
  the given axes, positive epsilon inside the square root and broadcast affine
  weights. `embedding(weight, ids)` gathers rows, accumulating repeated ids in
  reverse. `linear(x, weight, bias)` multiplies by [in, out] and adds [out].
* `conv2d(x, weight, bias, stride, padding)` is NCHW cross-correlation with
  [out, in, kh, kw] weights and [out] bias. `max_pool2d(x, kernel, stride,
  padding)` and `avg_pool2d` use square windows. Stride is positive. Both
  axes use the same symmetric padding, smaller than each kernel extent.
  Only complete windows of the padded image contribute, with floor division.
  Convolution and average pooling include zeros in the padding. Max pooling
  repeats edge values so a tie always selects the first real pixel, even for
  windows filled with negative infinity.

`Windows(x, spec)` materializes [batch, out_h, out_w, channels, kh, kw].
`Window` stores height, width, kh, kw, stride, padding and a replicate flag.
`FoldWindows(x, spec)` sums overlapping contributions in patch order back to
the original image size and is the transpose of that map. This pair keeps
the graph size independent of image size. Convolution projects all patches
with one packed matrix multiplication. Pooling reduces the last two axes.
A backend can fuse patch extraction into a matrix pack or a shader load.
The CPU executor reads unpadded windows as a view of the image and padded ones
as a view of a padded copy, so pooling never stores the patches.

## Differentiation

`gradients(mut g, loss, wrt: List[Value]) -> Result[List[Value], String]`
requires a rank-zero loss. It seeds the loss with one and visits its ancestors
once in descending node order. The returned list follows `wrt`, including
duplicates. Each value has the dimensions of its corresponding argument.
An unused value receives exact zeros. Any intermediate or constant can be a
differentiation target.

Every contribution is an ordinary node. Repeated parents and overlapping paths
add in visit order, left operand before right within one node. Broadcast gradients
sum to the operand shape. Slices and gathers transpose to scatter and index-add,
and vice versa. A maximum routes its gradient through the first-winner mask.
The mask itself has derivative zero, including at ties by convention.
Differentiate any scalar made from the returned values again with `gradients`.
The rules describe real derivatives evaluated in FP32, with the stated choices
at ties. Domain errors and nonfinite arithmetic can propagate nonfinite gradients.

## Planning and execution

* `plan(g, outputs) -> Result[Plan, String]` follows only the requested Values
  and their ancestors. The plan owns the schedule, live constants, result
  buffers and shared scratch. It can outlive the graph. A buffer passes to a
  later step once its last reader has run. Views use their owner's buffer.
* `feed(mut p, name, data: List[f32]) -> Result[(), String]` copies row-major
  data into a live input's buffer without allocating. An unknown name or a wrong
  length fails before changing state. Feeding ends reading the outputs of the last
  run, because an output may be a view of an input.
* `run(mut p) -> Result[(), String]` computes all requested outputs. Feed every
  live input before the first run. Later runs retain the inputs not fed again. A
  missing input fails before changing state.
* `output(p, index) -> Result[List[f32], String]` returns an owned row-major
  copy of output number `index` in the requested order after a successful run.
* `output_view(p, index) -> Result[View[List[f32]] in p, String]` borrows a
  dense stored output without copying.
* `carry(mut p, name, index) -> Result[(), String]` before the first run connects
  a dense computed output to a same-shaped input. At the beginning of each
  subsequent run their buffers swap, unless the input was fed since the last one.
  Each input and output storage may participate in one such connection.
  This lets a parameter or moment stay in the plan between steps.

The plan turns every map, copy, binary operation and reduction into one form of
loop nest. Adjacent axes with matching strides merge, and an elementwise result
with a single reader joins that reader's nest, which computes it in blocks that
stay in the first-level cache. Reductions read permuted, sliced and broadcast
views in place and vectorize across output groups, never inside one sum. A step
may write over an operand it reads for the last time. Steps run one after
another, and after the first run `run` allocates nothing.

`run(mut p)` stays on the calling thread. `run_with(mut p, workers, each)` cuts
each large step into at most `workers` parts along whole output groups or rows,
never inside a sum, so any number of workers gives the same bits. Small steps
stay on the caller. The package holds no authority to start tasks: `each` gets
the parts of one step, runs them, and returns their results in the same order.

```hirsel
tensor.run_with(
    mut p,
    4,
    fn(take parts) waits {
        task.map(
            4,
            take parts,
            fn(take part) {
                task.spawn_unit(tasks, bytes tensor.part_bytes(part), take part, tensor.run_part)
            },
        )
    },
)?
```

Every part returns a fresh list, which the caller copies into the plan.

## Numeric contract

* Strict FP32 arithmetic rounds each product and addition separately. Sums and
  repeated index additions start at positive zero and visit logical row-major
  input order, independent of strides or axis-list order. Matrix products use
  `math.dense_f32` packing and ascending contraction index.
  `Exp`, `Ln` and `Tanh` use `math.elementary_f32`.
* `Mean` divides the ordered sum once by the integer group size converted to
  FP32 once. Empty sums are positive zero. Mean, max and first-max refuse a
  zero-length reduced axis. An empty axis list puts each element in its own
  group. Empty unreduced dimensions yield an empty result.
* Max propagates the first NaN. Otherwise the first largest element wins,
  including equal infinities and signed-zero ties. An all-negative-infinity
  group returns negative infinity. First means logical row-major order.
* Equal input bits and graph order specify equal result bits for strict CPU
  execution, alone or split among workers, including the sign of zero. NaN
  payloads are unspecified. No fast-math or GPU equivalence is implied.

The differential law checks every intermediate and its gradient with an
independent FP64 coordinate interpreter. It uses central differences with
step 10⁻⁵ and distinct maxima separated by at least 1/16. The absolute bounds
are 2 × 10⁻⁵ × (1 + |reference|) forward and 10⁻⁴ × (1 + |reference|) in reverse.
They allow FP32 rounding through short chains, with more room for accumulated
gradient contributions and cancellation. Hand-derived dyadic, tie and skipped
element cases compare bits. A second differential compares elementwise results,
sums and maxima over random permuted, stepped, offset and broadcast views with plain FP32
loops in logical order, to the bit, with signed zeros, infinities and NaN.

## Training and checkpoints

Use `uniform(mut rng, dims, low, high)` with an explicit `std.rand.Pcg`.
One PCG word supplies 24 high bits per row-major element. The affine map
uses FP64 before rounding to FP32. Save `std.rand.state` separately if
your data loader or sampling strategy consumes random draws.

1. Create a named input per parameter. Call `gradients` on the loss, then
   `updates(mut g, parameters, grads, algorithm)`. Choose `Sgd` with momentum
   and coupled weight decay, `Adam` with coupled decay, or `AdamW` with
   decoupled decay. The `@tensor/` prefix is reserved for optimizer inputs.
2. Call `training_plan(g, updates, outputs)` once. It binds zero moments
   and carries every parameter and moment to its next use. Copy the initial
   parameters and the batch in with `supply(mut t, name, data)`, then call
   `train(mut t)`, or `train_with(mut t, workers, each)` to split large steps
   as `run_with` does. After that supply just the batch. Omitted batch inputs
   retain their previous values.
3. `observation(t, i)` returns the requested forward or backward result for
   that step. `state(t, name)` copies a carried value **after** the update.
   `completed(t)` counts successful steps as a `u64`.

For a separate executor, `connections(updates)` gives each state input name
and its computed successor. `corrections(updates, completed)` returns the two
Adam scalars to feed as `@tensor/bc1` and `@tensor/bc2` for the next run. For each FP64 beta, compute
`-expm1((completed + 1) * ln(beta))` in FP64 (one for beta zero), then round
once to FP32. This avoids subtraction near one, a running power rounded at
every step, and an FP32 clock that would stall at 2²⁴. All tensor arithmetic
including the updates is ordinary graph code.

`save(t)` returns bytes after a successful step. Use `reload(mut fresh, raw)`
with a new training plan and then supply the next batch. Only carried state
is serialized. The caller owns storage, graph construction and batch order.
The little-endian HTCP v1 format records a u32 version, optimizer tag and
settings, ordered names and shapes, the completed step, dense FP32 tensors
and a trailing SHA-256. Reload derives the header and total length from the
plan, verifies the digest and decodes all values before installing any state.

From the workspace root run
`hirsel test tensor --all --grant Tasks --grant Fs --fixture vectors=tensor/vectors`.
The [training vectors](vectors/README.md) check each update. A separate law
compares one four-token, width-eight, two-head block with `hirsel.ai/gpt2`.
About 300 rounded operations at unit scale give an absolute loss tolerance
of 2 × 10⁻⁵. Four positions contribute to shared gradients, allowing 10⁻⁴
per entry. Only the test target depends on GPT-2.
