# Third-party notices

The [MIT License](LICENSE) covers the work of the STRATOS authors. It does not cover the material on this page, which
keeps its own terms.

## Included in the browser pages

**three.js** is bundled into the built pages, under this licence:

```text
The MIT License

Copyright © 2010-2023 three.js authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```

## Media files

| File | Source and terms |
|---|---|
| `visualization/frontend/public/audio/space.bg.mp3` | **Not free to reuse.** Its tags name a recording of "Cornfield Chase" by Hans Zimmer, and no permission is recorded. It is left out of the Python packages and the Docker image. Do not redistribute it; remove or replace it before the repository becomes public. |
| `visualization/frontend/public/textures/earth_daymap.jpg` | Its metadata carries the name `land_shallow_topo_2048`, an image of NASA's Blue Marble collection. Credit: NASA Goddard Space Flight Center, image by Reto Stöckli. NASA images are generally not protected by copyright. The download itself was not recorded. |

## Python packages

STRATOS does not include these. pip installs them under their own licences.

| Package | Licence |
|---|---|
| gymnasium, pydantic, PyYAML, FastAPI, Stable-Baselines3, causal-learn, plotly | MIT |
| numpy, pandas, networkx, PyTorch, uvicorn, openenv-core | BSD |
| pyarrow, openai, transformers, peft, accelerate, streamlit | Apache 2.0 |

## Language models

The Qwen3 weights used in `notebooks/grpo_qwen3_training.ipynb` are not in this repository. They have their own licence.
