# Third-party notices

The upstream scorer files in `mmmu_scorer/` and `geneval_scorer/` carry MIT headers.
They derive from [InternVL](https://github.com/OpenGVLab/InternVL) and
[GenEval](https://github.com/djghosh13/geneval), respectively, via
[BAGEL](https://github.com/ByteDance-Seed/Bagel/tree/a2fa77dd8caeefc41e6607ae0ec17408d3f4ee9f/eval).
Local changes include literal parsing of answer options, optional CPU scoring,
input validation and stable ordering of the six GenEval task scores.
The original copyright notices are retained below and in the source files.

Marigold, benchmark data and detector weights are downloaded separately.
Consult each upstream project for its terms.

```text
MIT License

Copyright (c) 2023 OpenGVLab
Copyright (c) 2023 Dhruba Ghosh
Copyright (c) 2025 Bytedance Ltd. and/or its affiliates.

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
```
