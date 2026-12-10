# Third-party notices

PolySplat includes or derives from the components below. The repository-level
MIT license applies to original PolySplat contributions; third-party portions
remain under their respective licenses.

## FlashGS

Parts of the rasterizer and Python integration are derived from
[FlashGS](https://github.com/InternLandMark/FlashGS), pinned as the benchmark
baseline at commit `cdfc4e4002318423eda356eed02df8e01fa32cb6`.

MIT License

Copyright (c) 2024 InternLandMark

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## OpenGL Mathematics (GLM)

GLM 0.9.9.8 is vendored under `csrc/glm/`. Its license is reproduced in
[`LICENSES/GLM.txt`](LICENSES/GLM.txt).

## External software and datasets

Comparator implementations and reference-training tools are not bundled.
Their pinned repositories are recorded in
[`data/configs/software-lock.json`](data/configs/software-lock.json).

Datasets and pretrained models are not redistributed. Their provenance and
terms are documented in
[`data/THIRD_PARTY_DATA.md`](data/THIRD_PARTY_DATA.md).
