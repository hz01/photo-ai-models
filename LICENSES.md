# Licenses and attribution

The files in this repository are format conversions (PyTorch → ONNX, weight
compression) of the models below. They are redistributed under the original
licenses. Changes: exported to ONNX with fixed input size and baked-in
input/output normalisation; weights stored in reduced precision; in v2,
equivalent NPU-friendly operations (see README).

## GFPGAN v1.4 — `v1/face_restore.onnx`

- Source: https://github.com/TencentARC/GFPGAN (weights: release v1.3.0, `GFPGANv1.4.pth`)
- Copyright (C) 2021 THL A29 Limited, a Tencent company.
- License: Apache License 2.0 — https://www.apache.org/licenses/LICENSE-2.0
- Notice: the GFPGAN repository lists third-party components (BasicSR, StyleGAN2-pytorch,
  DFDNet, and code derived from NVIDIA's StyleGAN2 under the NVIDIA Source Code License).
  See https://github.com/TencentARC/GFPGAN/blob/master/LICENSE.

## 4xNomos2_realplksr_dysample — `v1/`–`v3/photo_ultra_x4.onnx`

- Source: https://github.com/Phhofm/models/releases/tag/4xNomos2_realplksr_dysample
- Author: Philip Hofmann (Phhofm). Architecture: RealPLKSR (dslisleedh/PLKSR, neosr) + DySample.
- License: Creative Commons Attribution 4.0 International — https://creativecommons.org/licenses/by/4.0/

## 2xPublic_realplksr_dysample_layernorm_real — `v1/`–`v3/photo_x2.onnx`

- Source: https://github.com/Phhofm/models/releases/tag/2xPublic_realplksr_dysample_layernorm_real
- Author: Philip Hofmann (Phhofm).
- License: Creative Commons Attribution 4.0 International — https://creativecommons.org/licenses/by/4.0/

## RealESRGAN_x4plus_anime_6B — `v1/anime_x4.onnx`

- Source: https://github.com/xinntao/Real-ESRGAN (release v0.2.2.4)
- Copyright (c) 2021, Xintao Wang. All rights reserved.
- License: BSD 3-Clause — https://github.com/xinntao/Real-ESRGAN/blob/master/LICENSE

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met: (1) Redistributions
of source code must retain the above copyright notice, this list of conditions and
the following disclaimer. (2) Redistributions in binary form must reproduce the
above copyright notice, this list of conditions and the following disclaimer in the
documentation and/or other materials provided with the distribution. (3) Neither
the name of the copyright holder nor the names of its contributors may be used to
endorse or promote products derived from this software without specific prior
written permission. THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND
CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES ARE DISCLAIMED.

## DDColor-T (ddcolor_paper_tiny) — `v3/colorize.onnx`

- Source: https://github.com/piddnad/DDColor (weights: https://huggingface.co/piddnad/DDColor-models)
- Paper: Kang et al., "DDColor: Towards Photo-Realistic Image Colorization via Dual Decoders", ICCV 2023.
- Authors: Xiaoyang Kang, Tao Yang, Wenqi Ouyang, Peiran Ren, Lingzhi Li, Xuansong Xie (Alibaba DAMO Academy).
- License: Apache License 2.0 — https://www.apache.org/licenses/LICENSE-2.0
- Changes: exported to ONNX at 512×512, output divided by 128, weights stored in int8/fp16.

## IS-Net "general use" (DIS) — `v3/cutout.onnx`

- Model: https://github.com/xuebinqin/DIS — Qin et al., "Highly Accurate Dichotomous Image Segmentation", ECCV 2022.
- License: Apache License 2.0 — https://www.apache.org/licenses/LICENSE-2.0
- ONNX export: rembg, https://github.com/danielgatis/rembg — Copyright (c) 2020 Daniel Gatis, MIT License
  (Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
  associated documentation files, to deal in the Software without restriction, subject to including the
  copyright notice and this permission notice in all copies or substantial portions of the Software.
  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND.)
- Changes: graph pruned to the final output, input normalisation added, weights stored in int8/fp16.

## Big LaMa (LaMa: Resolution-robust Large Mask Inpainting with Fourier Convolutions) — `v7/inpaint.onnx`

- Source: https://github.com/advimman/lama — Suvorov, Logacheva, Mashikhin, Remizova, Ashukha, Silvestrov,
  Kong, Goka, Park, Lempitsky, "Resolution-robust Large Mask Inpainting with Fourier Convolutions", WACV 2022.
- Weights: the published Big LaMa checkpoint (TorchScript copy used for the export:
  https://github.com/Sanster/models/releases/tag/add_big_lama).
- License: Apache License 2.0 — https://www.apache.org/licenses/LICENSE-2.0
- Changes: the FFTs of the Fourier units are computed as DFT matrix products (same function, ≥ 140 dB
  against the original), spectral-convolution channels reordered (real block, imaginary block), exported
  to ONNX at 512×512 with one 4-channel input (RGB + mask), weights stored in int8/fp16. No retraining.
