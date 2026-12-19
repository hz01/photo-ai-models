# photo-ai-models

ONNX image models that the Upscalr app downloads once, on demand, and then runs
**entirely on the device** (no photo ever leaves the phone). Smaller models ship
inside the app; the larger optional ones live here.

Files are versioned by folder (`v1/` … `v7/`) so a published URL never changes content.
Each folder has a `SHA256SUMS` file; the app verifies every download against it.

| File | Use | Upstream | Author | License |
|---|---|---|---|---|
| `v1/face_restore.onnx` | Face restoration (512×512) | GFPGAN v1.4 | Tencent ARC | Apache-2.0 (see notice below) |
| `v3/photo_ultra_x4.onnx` | Photo 4× "Max detail" | 4xNomos2_realplksr_dysample | Philip Hofmann (Phhofm) | CC-BY-4.0 |
| `v3/photo_x2.onnx` | Photo 2× "Max detail" | 2xPublic_realplksr_dysample_layernorm_real | Philip Hofmann (Phhofm) | CC-BY-4.0 |
| `v5/photo_ultra_x4_body.onnx`, `v5/photo_ultra_x4_head.onnx` | Photo 4× "Max detail" (iOS, split) | 4xNomos2_realplksr_dysample | Philip Hofmann (Phhofm) | CC-BY-4.0 |
| `v5/photo_x2_body.onnx`, `v5/photo_x2_head.onnx` | Photo 2× "Max detail" (iOS, split) | 2xPublic_realplksr_dysample_layernorm_real | Philip Hofmann (Phhofm) | CC-BY-4.0 |
| `v6/photo_span_x2_{256,512}.tflite` | Photo 2× SPAN (Android LiteRT NPU/GPU) | 2xNomosUni_span_multijpg_ldl | Philip Hofmann (Phhofm) | CC-BY-4.0 |
| `v6/photo_span_x4_{256,512}.tflite` | Photo 4× SPAN (Android LiteRT NPU/GPU) | 4xNomosUni_span_multijpg | Philip Hofmann (Phhofm) | CC-BY-4.0 |
| `v6/fast_x4_denoise_{low,medium,high}_{256,512}.tflite` | Photo 4× denoise low/med/high (Android LiteRT NPU/GPU) | realesr-general-x4v3 / wdn | Xintao Wang et al. | BSD-3-Clause |
| `v6/anime_fast_x4_{256,512}.tflite` | Anime 4× fast (Android LiteRT NPU/GPU) | realesr-animevideov3 | Xintao Wang et al. | BSD-3-Clause |
| `v6/light_fix_x1_{256,512}.tflite` | Light & exposure fix (Android LiteRT NPU/GPU) | 1xExposureCorrection_compact | Philip Hofmann (Phhofm) | CC-BY-4.0 |
| `v1/anime_x4.onnx` | Anime 4× "Max detail" | RealESRGAN_x4plus_anime_6B | Xintao Wang et al. | BSD-3-Clause |
| `v3/colorize.onnx` | Colorize black-and-white photos (512×512) | DDColor-T (ddcolor_paper_tiny) | Xiaoyang Kang et al., Alibaba DAMO Academy | Apache-2.0 |
| `v3/cutout.onnx` | Background removal mask (1024×1024) | IS-Net general use (DIS) | Xuebin Qin et al.; ONNX export: Daniel Gatis (rembg) | Apache-2.0 (model), MIT (export) |
| `v7/inpaint.onnx` | Magic Eraser: fills the area the user paints over (512×512, RGB + mask) | Big LaMa | Roman Suvorov et al. (Samsung AI Center Moscow) | Apache-2.0 |

Full attribution and license texts: [LICENSES.md](LICENSES.md).

## How these files were made

Exported from the original PyTorch weights with `tools/models/convert_models.py`
in the app repository: fixed tile input, float32 NCHW RGB in [0, 1], weights
stored as fp16 (or per-channel int8 for GFPGAN) and expanded to fp32 by
constant-folded Cast/Mul nodes. Each export was checked against the fp32
PyTorch output (PSNR ≥ 45 dB). No retraining or fine-tuning was done.

### v2 (RealPLKSR models)

Same weights and same output as v1 (≥ 133 dB PSNR between them), exported with
NPU-friendly operations: the partial large-kernel convolution uses Split + Concat
instead of an in-place slice write (ScatterND), and Mish is written as
x·tanh(log(1+eˣ)) instead of Softplus. This lets the whole graph run on the
Qualcomm Hexagon NPU. v1 files stay available for older app builds.

### v3 (RealPLKSR models)

As v2, exported with a 256×256 input (v1/v2: 128 and 160). Larger tiles need
less overlap between neighbouring tiles, so the same photo takes about a
quarter less computation, and NPUs/GPUs get fewer, larger jobs.

### v4 (RealPLKSR models, iOS)

The v3 models cut in two at the input of the DySample upsampler, made with
`tools/models/split_dysample.py` in the app repository. `*_body.onnx`
(photo → 48 / 12 feature channels at the input size) holds the RealPLKSR trunk,
almost all of the computation; `*_head.onnx` (features → photo) is DySample and
the final convolution. The iOS app runs the body on the Neural Engine or GPU and
the head on the CPU: Core ML could not run the full models. In the body, shape
computations are folded to constants and Mish is written with Sigmoid
(x·s(2−s)/(1+(1−s)²), s = σ(x), an exact identity). Same weights; body + head
match v3 at ≥ 128 dB PSNR.

### v5 (RealPLKSR models, iOS)

v4 with one fix in the body: the 1×1 convolution that replaces the input
repeat (`/net/RepeatConv`) now spells out its pads, strides and dilations.
Without them ONNX Runtime's Core ML converter omitted ML Program's required
`pad` and Core ML refused to compile the model ("Required param 'pad' is
missing"), so v4 never ran on the Neural Engine or GPU. Heads are identical to
v4. v4 stays published for app builds that still point to it.

### v6 (LiteRT `.tflite` models, Android)

Converted from the bundled ONNX fp32 models (`photo_span_x2`, `photo_span_x4`,
`fast_x4_denoise_low`, `fast_x4_denoise_medium`, `fast_x4_denoise_high`,
`anime_fast_x4`, `light_fix_x1`) at fixed NHWC tile sizes (`256×256` and
`512×512`) with float16 weights and native 4D `DEPTH_TO_SPACE` (`CRD → DCR`
channel permutation) for LiteRT `2.4.1` on Android (MediaTek NeuroPilot NPU,
Google Tensor NPU, and LiteRT OpenCL/ML Drift GPU). Numerically verified against
ONNX Runtime CPU (`RMSE ≤ 0.000205`). Downloaded on demand by the app on
Android devices that use LiteRT backends.

### v3/colorize.onnx

DDColor-T exported from `ddcolor_paper_tiny.pth`: input = the photo's lightness
as gray RGB at 512×512, output = Lab a/b colour channels / 128. The app adds
the colour to the photo's own full-resolution lightness. Large weight tensors
are stored as int8, small ones as fp16 (53 dB vs fp32 on the a/b output).

### v3/cutout.onnx

IS-Net "general use" from rembg's ONNX export: pruned to the final mask
output, input changed to RGB in [0, 1] (the `- 0.5` normalisation is part of
the graph). Large weight tensors int8, small ones fp16; on test photos no
mask pixel differs from the original model by more than 10 %.

### v7 (Magic Eraser, Big LaMa)

Big LaMa (WACV 2022, Apache-2.0) exported with `tools/models/lama_export.py` in
the app repository. The Fourier units' FFTs are written as products with
constant DFT matrices for the fixed 64×64 feature map (512 input / 8), so the
graph is only Conv, MatMul, Add, Relu and a few element-wise ops: it runs on
NPUs, GPUs and Core ML, where FFT operators do not. Same function as the
original (≥ 140 dB PSNR); input `input` (1,4,512,512) = RGB in [0,1] plus the
mask (1 = remove), output `output` (1,3,512,512). Weights: int8 for tensors
with ≥ 100k elements, fp16 for the rest (≥ 44 dB inside the hole vs fp32).
