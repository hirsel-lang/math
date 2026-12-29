# Ten-step training traces

`traces.bin` contains only the synthetic inputs and PyTorch FP32 results used
by `ten_steps_match_optimizer_and_cnn_traces`. SHA-256 of the 80,476 bytes is
`c61a1ff62c1944469e9281c3157982d4271d322de04521ab2b55934415d8f780`.
The source is the `hirsel-tensor-vectors-v1` math subset, SHA-256
`2f51693bca2abdd2b8e2d8537900ec803990ecbd9940965252635b8f1a6dc105`.
The reference used PyTorch 2.16.0 CPU with one thread and MKLDNN disabled.
The CNN uses explicit AdamW arithmetic with correctly rounded NumPy square
root. Independent FP64 formulas also checked the optimizer traces.

All arrays are little-endian, row-major FP32 except for the signed 32-bit
class IDs. There is no header or padding. Read in this order.

1. For SGD, Adam, then AdamW, read eight initial weights followed by ten
   records of eight gradients, eight updated weights, and the updated
   velocity (SGD) or both moments in order (Adam and AdamW). SGD uses
   learning rate 0.05 and momentum 0.9. Both Adam variants use learning
   rate 0.001, betas 0.9 and 0.999 and epsilon 10⁻⁸. All use decay 0.01.
2. Read initial convolution weights [4,1,3,3] and bias [4], then linear
   weights [64,5] and bias [5]. Each of ten AdamW records contains images
   [4,1,10,10], labels [4], logits [4,5], mean loss, then four groups in
   parameter order. The groups are gradients, updated weights, first moments
   and second moments. The model uses valid convolution, ReLU, 2×2 max
   pooling with stride 2, linear projection and cross-entropy.

The absolute tolerances follow the reference's FP32 operation budgets.
About 100 rounded operations over ten optimizer steps give 6 × 10⁻⁶.
The CNN budget covers linear products of up to 1,352 terms and convolution
gradients of up to 21,632 terms on the larger digit model. Use 10⁻⁴ for
outputs and state and 10⁻³ for gradients. Nonfinite differences fail.
