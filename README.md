# Unlimited SVG for Pinokio

[![Install with Pinokio](https://badges.pinokio.co/install.svg)](https://pinokio.co/resolve?url=https://github.com/cocktailpeanut/unlimited-svg.pinokio)

Turn a PNG, JPEG, or WebP into an editable SVG on your computer. Drop in one image, compare the original with the vector preview, and download the `.svg` file.

![The converter showing a photograph of a room beside its generated SVG](docs/conversion-preview.png)

This launcher adds a local browser interface to Baidu’s Unlimited-SVG model. Baidu also provides a hosted demo you can try without installing the model. [Hosted demo](https://huggingface.co/spaces/baidu/Unlimited-SVG) · [Baidu’s GitHub repository](https://github.com/baidu/Unlimited-SVG) · [Model weights](https://huggingface.co/baidu/Unlimited-SVG) · [Project page](https://unlimited-svg.github.io/)

## Will it run on my computer?

| System | What you need | What has been tested |
| --- | --- | --- |
| macOS | An Apple Silicon Mac. The launcher uses 8-bit MLX. | Install, Start, conversion, SVG download, Update, and Reset tested on an M1 Max with 64 GiB of unified memory. The MLX runner’s author reports about 5 GB of peak memory on a 16 GB M4 Mac mini. |
| Windows x64 or Linux x86-64, including Colab | NVIDIA compute capability **7.5, 8.0, or 8.6** uses FP16 with a CUDA 12.4-compatible driver. This includes the 16 GB Colab T4 and the A100. | Packages resolved for both systems. The FP16 loader and checkpoint produced a valid SVG in a Mac test with CUDA calls redirected to Metal. A conversion on an actual Colab T4 is still pending. |
| Windows x64 or Linux x86-64 | NVIDIA compute capability **8.9 or newer** uses FP8. The installer selects CUDA 13.0 on R580 and newer drivers. Ada and Hopper can also use the CUDA 12.6 build with a compatible older driver. | FP8 packages resolved for both systems. The FP8 runner’s author converted a flowchart on an 8 GB RTX 5060 Laptop GPU using CUDA 13.0 and 6.48 GiB of peak reserved VRAM. End-to-end testing of the launcher on NVIDIA is still pending. |

**On Colab**, select a GPU runtime and run **Install**. The installer uses Pinokio’s GPU target and driver to select the backend. A T4 uses FP16 even with a CUDA 13-compatible driver. The FP16 weights alone take about 6.7 GB. Image encoding and long SVGs need additional GPU memory. A related FP16 port completed long conversions on a 16 GB V100. [FP16 port and measurements](https://github.com/HCLEMINI/unlimited-svg-v100/blob/master/README_en.md)

The launcher requires Apple Silicon or a supported NVIDIA GPU. [Check your NVIDIA GPU](https://developer.nvidia.com/cuda/gpus) · [MLX runner and measurements](https://huggingface.co/dennny123/Unlimited-SVG-mlx-8bit) · [FP8 runner and measurements](https://huggingface.co/Essid/Unlimited-SVG-FP8)

**Other low-memory options for manual setup** include a [4-bit MLX model for Apple Silicon](https://huggingface.co/Xylolabs/Unlimited-SVG-MLX-4bit) and a [GGUF runner whose author tested an AMD GPU with CPU image encoding](https://huggingface.co/markldn/Unlimited-SVG-GGUF).

## Install and convert

1. Install [Pinokio Desktop](https://desktop.pinokio.co/), then select **Install with Pinokio** at the top of this README to open the launcher.
2. Open **Unlimited SVG** in Pinokio and select **Install**. Pinokio sets up Python and downloads the model for your machine.
3. Select **Start** and open **Open Web UI**. Drop an image onto **Original** or select **choose a file**, then **Convert**. The model loads on the first conversion. Once it begins producing shapes, the preview draws them as they arrive and a pen marks the current point.
4. Compare both previews and select **Download SVG**. Select **Replace image** to convert another file.

**Windows FP8 disk space:** With Pinokio’s shared AI tools already installed, budget about **6.3 GB to download** and **7.4 GB installed** for the CUDA 13 build. The model files account for 4.26 GB and the unpacked Python packages for about 3.08 GB. Allow **15 GB of free disk space** for setup and caches. These estimates come from the Windows package files. A fresh Pinokio installation or a driver update needs additional space.

The input limit is **20 MiB and 24 megapixels**. Conversion preserves the image’s aspect ratio on a square working canvas and composites transparency over white. Images are processed locally using a temporary file during inference.

## Update or reset

Stop the app in Pinokio to access **Update** and **Reset**. Update pulls the configured tracking branch and refreshes the dependencies and model. Reset removes the local model and Python environment. SVGs you saved to your Downloads folder stay there.

## Local API

Use the URL Pinokio shows under **Open Web UI**. Replace port `12345` in the examples with the port from your running app.

| Request | Response |
| --- | --- |
| `GET /api/status` | JSON with the active backend (`mlx`, `fp16`, or `fp8`) and a `busy` boolean. |
| `POST /api/convert` | Send the raw image bytes with a content length and a content type of `image/png`, `image/jpeg`, `image/webp`, or `application/octet-stream`. A successful response contains the SVG as `image/svg+xml`. |

To follow a drawing as it is generated, add `Accept: application/x-ndjson` to the same POST. Each newline-delimited JSON record has a `text` field containing the next fragment of model output. The terminal record has either an `svg` field containing the complete validated drawing or an `error` field. Only the terminal SVG is ready to save.

Errors include a JSON `error` message. HTTP 409 means another conversion is running. HTTP 422 means the model produced an incomplete or invalid drawing.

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
