# Ten-step training traces

`traces.bin` contains only the synthetic inputs and PyTorch FP32 results used
by `ten_steps_match_optimizer_and_cnn_traces`. SHA-256 of the 80,476 bytes is
`4da7c1de7d3eecef64ad30e66dd3f7a43ff534a2df3d4e23c7eca6c3ea8c7422`.
The optimizer traces and CNN initial weights come from the
`hirsel-tensor-vectors-v1` math subset, SHA-256
`2f51693bca2abdd2b8e2d8537900ec803990ecbd9940965252635b8f1a6dc105`.
The CNN uses synthetic images and labels. Starting from `s = 123456`,
advance `s = (1664525 * s + 1013904223) mod 2³²` before each draw.
The first 4,000 high 16-bit words divided by 65,536 give the pixels.
The next 40 high words modulo five give the labels. Recompute the trace
with those inputs. The reference used PyTorch 2.16.0 CPU with one thread and MKLDNN disabled.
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
