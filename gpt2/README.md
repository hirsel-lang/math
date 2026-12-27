# Hirsel GPT-2

This package lives in the math repository and depends on `hirsel.ai/math@1`. Its module
`model` spawns helper units, so a dependency on it needs `authority: [Tasks]`.

`hirsel.ai/gpt2` reads a version 3 checkpoint from [llm.c](https://github.com/karpathy/llm.c) and runs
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
let mut model = result.unwrap(gpt2.model.from_checkpoint(raw))
gpt2.model.prepare(mut model, 4, 64, 4)
let opt = gpt2.model.Adam(learning_rate: 1e-4f32, beta1: 0.9f32, beta2: 0.999f32, eps: 1e-8f32, weight_decay: 0.01f32)
for step in 1u32 .. 11 {
    let loss = gpt2.model.forward(mut model, tasks, inputs, targets)
    gpt2.model.zero_grad(mut model)
    gpt2.model.backward(mut model, tasks)
    gpt2.model.update(mut model, tasks, opt, step)
}
let mut params: List[f32] = list.new()
gpt2.model.read(model, gpt2.model.Parameters, mut params)
```

## Build and verify

From the repository root:

```sh
hirsel test gpt2 --frozen --grant Tasks
```

`model_laws.hirsel` checks that one, two and four workers give the same bits for every tensor.
