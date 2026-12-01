# Unlimited SVG for Pinokio

[![Install with Pinokio](https://badges.pinokio.co/install.svg)](https://pinokio.co/resolve?url=https://github.com/cocktailpeanut/unlimited-svg.pinokio)

Turn a PNG, JPEG, or WebP into an editable SVG on your computer. Drop in one image, compare the original with the vector preview, and download the `.svg` file.

![The converter showing a photograph of a room beside its generated SVG](docs/conversion-preview.png)

This launcher adds a local browser interface to Baidu’s Unlimited-SVG model. Baidu also provides a hosted demo you can try without installing the model. [Hosted demo](https://huggingface.co/spaces/baidu/Unlimited-SVG) · [Baidu’s GitHub repository](https://github.com/baidu/Unlimited-SVG) · [Model weights](https://huggingface.co/baidu/Unlimited-SVG) · [Project page](https://unlimited-svg.github.io/)

## Will it run on my computer?

| System | Default inference backend |
| --- | --- |
| Apple Silicon Mac | 8-bit MLX. Install, conversion, download, Update and Reset have been tested on an M1 Max. |
| Windows x64 or Linux x86-64 with supported NVIDIA CUDA | A GPU-accelerated llama.cpp server running Baidu's Unlimited-SVG model in GGUF format. The model stays loaded between images until you stop the app. |

**NVIDIA model selection** uses Pinokio’s GPU target and driver, then measures free VRAM on the CUDA device. The RTX 5080 uses Q8_0 with at least 9 GiB free. The T4 and other Turing cards use Q5_K_M with at least 7 GiB free. Other supported cards with 7 to under 9 GiB free also use Q5_K_M. Below 7 GiB free the installer tries Q4_K_M. If a model runs out of GPU memory during the installation check, the installer tries the next smaller model. Actual capacity depends on other applications using the GPU.

Install builds and caches the model author's pinned CUDA engine for your GPU architecture. T4 and RTX 5080 both use a CUDA 12.8 build when the installer provisions its own toolkit. On Windows, compilation uses the Visual Studio C++ tools supplied by Pinokio. The first build can take time and later installs reuse it on the same GPU architecture. This engine processes each image as a single 2048 × 2048 view. The installer runs a two-token image conversion with the selected model and vision projector before activating the backend. [Engine source](https://github.com/NairoDorian/llama.cpp/tree/3c21395dea93d2659d92e261558f7827ee690854) · [Q8, Q4 and vision projector](https://huggingface.co/Nairod785/Unlimited-SVG-GGUF/tree/5af350dc5e7b836ba2c0aafde1afc21fa713f354) · [Q5 weights](https://huggingface.co/Xylolabs/Unlimited-SVG-GGUF/tree/8c07179d6640d0fbd4c38e603d65e4a99ca2d3a2) · [Apple MLX model](https://huggingface.co/dennny123/Unlimited-SVG-mlx-8bit)

On Colab, select an NVIDIA GPU runtime before running **Install**. A previous Q5 command-line build converted a 165 × 370 illustration on a Colab T4 in 36 seconds, including loading. The Windows RTX 5080 and the new resident CUDA engine still need device-specific timing measurements. The model generates SVG tokens sequentially, so detailed images can take longer even after the model is loaded.

## Install and convert

1. Install [Pinokio Desktop](https://desktop.pinokio.co/), then select **Install with Pinokio** at the top of this README to open the launcher.
2. Open **Unlimited SVG** in Pinokio and select **Install**. Pinokio sets up Python and downloads the model for your machine.
3. Select **Start** and open **Open Web UI**. Drop an image onto **Original** or select **choose a file**, then **Convert**. The model loads on the first conversion. Once it begins producing shapes, the preview draws them as they arrive and a pen marks the current point.
4. Compare both previews and select **Download SVG**. Select **Replace image** to convert another file.

On NVIDIA, the model and projector downloads together range from about 2.8 GB (Q4) to 4.0 GB (Q8). When a separate toolkit is needed, the Linux CUDA 12.8 build tools add about 0.84 GB to download and occupy 2.5 GiB after installation. Allow additional space for compilation and package caches.

The input limit is **20 MiB and 24 megapixels**. The converter processes images locally, preserves their aspect ratio on a square working canvas, and composites transparency over white.

## Update or reset

Stop the app in Pinokio to access **Update** and **Reset**. Update pulls the configured tracking branch and runs the installer. An existing NVIDIA FP8 or FP16 installation switches to GGUF after the GPU image check succeeds. Reset removes the local model and Python environment. SVGs you saved to your Downloads folder stay there.

## Local API

Use the URL Pinokio shows under **Open Web UI**. Replace port `12345` in the examples with the port from your running app.

| Request | Response |
| --- | --- |
| `GET /api/status` | JSON with the active backend (`mlx`, `fp8`, `fp16`, or `gguf`) and a `busy` boolean. |
| `POST /api/convert` | Send the raw image bytes with a content length and a content type of `image/png`, `image/jpeg`, `image/webp`, or `application/octet-stream`. A successful response contains the SVG as `image/svg+xml`. |

To follow a drawing as it is generated, add `Accept: application/x-ndjson` to the same POST. Each newline-delimited JSON record has a `text` field containing the next fragment of model output. The terminal record has either an `svg` field containing the complete validated drawing or an `error` field. Only the terminal SVG is ready to save.

Errors include a JSON `error` message. HTTP 409 means another conversion is running. HTTP 422 means the model produced an incomplete or invalid drawing.

On GGUF, the Pinokio terminal shows the loaded model and the time spent processing the image and prompt, the generated token count, decoding speed, and total request time.

### curl

```sh
curl --fail --header "Content-Type: image/png" --data-binary "@input.png" "http://127.0.0.1:12345/api/convert" --output drawing.svg
```

### Python

```python
from pathlib import Path
from urllib.request import Request, urlopen

request = Request(
    "http://127.0.0.1:12345/api/convert",
    data=Path("input.png").read_bytes(),
    headers={"Content-Type": "image/png"},
)
with urlopen(request) as response:
    Path("drawing.svg").write_bytes(response.read())
```

### JavaScript (Node.js)

```javascript
import { readFile, writeFile } from "node:fs/promises";

const response = await fetch("http://127.0.0.1:12345/api/convert", {
  method: "POST",
  headers: { "Content-Type": "image/png" },
  body: await readFile("input.png")
});
if (!response.ok) throw new Error((await response.json()).error);
await writeFile("drawing.svg", Buffer.from(await response.arrayBuffer()));
```

The model and community runners retain their upstream licenses. The bundled Geist font is distributed under its [SIL Open Font License](app/static/Geist-LICENSE.txt).
