# `hirsel.ai/tensor`

`hirsel.ai/tensor@1` is a pure-Hirsel tensor graph and serial CPU executor. A
`Graph` owns plain-data nodes and input storage. A `Value` is a node index, so
using a value twice keeps one parent and reverse mode accumulates both paths.
There are no closures or tape cycles.

## Public interface

```hirsel
let mut g = tensor.new()
let x = result.unwrap(tensor.input(mut g, [2u64, 3u64], data))
let w = result.unwrap(tensor.input(mut g, [3u64], bias))
let y = result.unwrap(tensor.add(mut g, x, w))       // trailing broadcast
let loss = result.unwrap(tensor.sum(mut g, y, 1))
let dx = result.unwrap(tensor.backward(mut g, loss, x))
let values = tensor.logical(result.unwrap(tensor.run(g, dx)))
```

`new`, `input`, `scalar`, `shape`, `dimensions`, `strides`, `values`, `run`,
`logical`, `get`, and `array_shape` are the graph and inspection functions.
`add`, `sub`, `mul`, `div`, `neg`, `exp`, `ln`, `tanh`, `add_scalar`, and
`mul_scalar` are elementwise operations. The four `*_broadcast` names expose
the same checked broadcast inference explicitly.

`sum`, `mean`, and `max` reduce one axis. `sum_axes`, `mean_axes`, and `max_axes`
accept a list of distinct axes and a `keepdim` flag. `max` uses the first
occurrence when equal values tie. `concat`, `stack`, `gather`, and `matmul`
provide structural operations. `matmul` accepts rank-two or batched operands
and broadcasts leading batch dimensions.

`slice(g, x, axis, start, end, step)`, `select`, `transpose`, `permute`,
`reshape`, `squeeze`, `unsqueeze`, and `expand` create shape, stride, and offset
views over the same graph storage. `reshape` is a view for dense strides and
creates an explicit `CopyReshape` node for a non-dense layout. `expand` uses
zero strides. Slice steps are positive and bounds are checked. Zero-size
shapes are valid. The rank limit is `MAX_RANK`.

All shape, rank, axis, index, stride, offset, and element-count failures are
ordinary `Error` values with the operation named in the message. `run` is a
simple serial executor. Its output preserves the node's shape and strides,
while `logical` returns values in row-major logical order. `backward` appends a
plain `Backward` graph node. Reverse mode handles repeated parents, overlapping
and stepped slices, zero-stride expansion, broadcasting, reductions, gather,
concatenate, stack, and batched matmul.

Milestone 1 deliberately guarantees correctness and deterministic serial
results. Worker planning, fused kernels, optimizers, checkpointing, convolution,
and GPU execution are later milestones.
