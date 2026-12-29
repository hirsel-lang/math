# Train a digit classifier

Run from the repository root with Hirsel 0.6.0 or later.

```sh
hirsel run examples/tensor_train --release --frozen
```

The program reads the [UCI Optical Recognition of Handwritten Digits
data](../../NOTICES.md#optical-recognition-of-handwritten-digits).
The 8×8 pixel counts are divided by 16. The model learns from all 3,823
training examples over 20 epochs, then classifies the 1,797 held-out
examples from different writers. It prints each epoch's mean training
loss and the final number of correct test predictions.

The [training graph](main.hirsel) starts with eight valid 3×3 filters,
ReLU and 2×2 max pooling at stride two. Flatten the channels in NCHW
order, project to ten logits and use mean cross-entropy. Gradients and
AdamW updates are part of the same plan. A second plan uses the final
parameters for inference. Both use batches of 32. The final partial batch
is padded with zero-weight rows and the loss is normalized by its actual
size. PCG seeds (1, 2) initialize weights and (3, 4) shuffle training rows.
The learning rate is 0.003, with betas 0.9 and 0.999, epsilon 10⁻⁸ and
decoupled weight decay 0.01.

## Optional MNIST trace

Put uncompressed training images and labels in a directory under the
working directory. The program accepts two relative IDX paths.

```sh
hirsel run examples/tensor_train --release --frozen -- \
    data/train-images-idx3-ubyte data/train-labels-idx1-ubyte
```

This runs ten consecutive batches in file order (320 images). Append
`--fixed-batch` to repeat the first 32 records for all ten steps. The
program checks IDX headers, lengths and label bounds. Input values are
divided by 255 in FP32. The 28×28 input yields 1,352 features per image.
AdamW uses learning rate 0.001 and the same remaining settings as above.

For reproducible comparisons, start the 32-bit LCG at 77777 and advance
`s = (1664525 * s + 1013904223) mod 2³²` before each draw. Map the upper
16 bits to a fraction by dividing by 65,536. Scale symmetrically in FP64
and round once to FP32. Fill the convolution weights, convolution biases,
linear weights and linear biases in order with radii 0.3, 0.1, 0.05 and
0.05 respectively.
