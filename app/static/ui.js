"use strict";

const byId = (id) => document.getElementById(id);
const fileInput = byId("file");
const pick = byId("pick");
const replace = byId("replace");
const original = byId("original");
const preview = byId("vector");
const convert = byId("convert");
const download = byId("download");
const statusLine = byId("status");
let sourceFile = null;
let sourceUrl = "";
let resultUrl = "";
let converting = false;
let selection = 0;
let pendingImage = false;

function status(message, error = false) {
  statusLine.textContent = message;
  statusLine.classList.toggle("error", error);
}

function controls() {
  convert.disabled = !sourceFile || converting || pendingImage;
  download.disabled = !resultUrl || converting || pendingImage;
  pick.disabled = replace.disabled = converting;
}

function clearResult() {
  preview.hidden = true;
  preview.removeAttribute("src");
  URL.revokeObjectURL(resultUrl);
  resultUrl = "";
  byId("placeholder").hidden = false;
  byId("empty-label").textContent = "Your vector will appear here";
  byId("result-meta").textContent = "";
  byId("result-detail").textContent = "Editable SVG";
}

function size(bytes) {
  return bytes < 1024 * 1024
    ? (bytes / 1024).toFixed(1) + " KiB"
    : (bytes / (1024 * 1024)).toFixed(1) + " MiB";
}

async function choose(file) {
  if (!file || converting) return;
  const current = ++selection;
  pendingImage = true;
  controls();
  let url = "";
  try {
    if (
      !/\.(png|jpe?g|webp)$/i.test(file.name) &&
      !["image/png", "image/jpeg", "image/webp"].includes(file.type)
    ) {
      throw new Error("Choose a PNG, JPG or WebP image.");
    }
    if (file.size > 20 * 1024 * 1024) throw new Error("Choose an image smaller than 20 MiB.");
    url = URL.createObjectURL(file);
    const check = new Image();
    check.src = url;
    try {
      await check.decode();
    } catch {
      throw new Error("This image could not be opened. Try another file.");
    }
    if (current !== selection) return;
    if (check.naturalWidth * check.naturalHeight > 24000000)
      throw new Error("Use an image with at most 24 megapixels.");
    clearResult();
    URL.revokeObjectURL(sourceUrl);
    sourceUrl = url;
    url = "";
    sourceFile = file;
    original.src = sourceUrl;
    original.hidden = false;
    pick.hidden = true;
    replace.hidden = false;
    byId("drop").classList.add("loaded");
    byId("source-meta").textContent = check.naturalWidth + " × " + check.naturalHeight;
    byId("file-detail").textContent = file.name + " · " + size(file.size);
    status("");
  } catch (error) {
    if (current === selection) status(error.message, true);
  } finally {
    if (url) URL.revokeObjectURL(url);
    if (current === selection) {
      pendingImage = false;
      controls();
    }
  }
}

pick.onclick = replace.onclick = () => fileInput.click();
fileInput.onchange = () => {
  choose(fileInput.files[0]);
  fileInput.value = "";
};
const drop = byId("drop");
for (const eventName of ["dragenter", "dragover", "dragleave", "drop"]) {
  drop.addEventListener(eventName, (event) => {
    event.preventDefault();
    drop.classList.toggle("drag", !converting && ["dragenter", "dragover"].includes(event.type));
    if (event.type === "drop") choose(event.dataTransfer.files[0]);
  });
}
window.addEventListener("dragover", (event) => event.preventDefault());
window.addEventListener("drop", (event) => event.preventDefault());

convert.onclick = async () => {
  if (convert.disabled) return;
  converting = true;
  clearResult();
  controls();
  const output = byId("output");
  output.classList.add("working");
  output.setAttribute("aria-busy", "true");
  convert.firstChild.textContent = "Converting ";
  byId("empty-label").textContent = "Drawing your vector…";
  status("Converting locally. Detailed images can take a few minutes.");
  const start = performance.now();
  try {
    const response = await fetch("/api/convert", {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream" },
      body: sourceFile,
    });
    if (!response.ok) {
      const reason = await response.json().catch(() => ({}));
      throw new Error(reason.error || "Conversion failed. Try again.");
    }
    const svg = await response.blob();
    resultUrl = URL.createObjectURL(svg);
    preview.src = resultUrl;
    await preview.decode();
    preview.hidden = false;
    byId("placeholder").hidden = true;
    byId("result-meta").textContent = size(svg.size);
    byId("result-detail").textContent =
      "Converted in " + ((performance.now() - start) / 1000).toFixed(1) + " s";
    status("SVG ready to download.");
  } catch (error) {
    clearResult();
    status(
      error.message === "Failed to fetch"
        ? "Lost the connection. Check that the app is running, then try again."
        : error.message,
      true,
    );
  } finally {
    output.classList.remove("working");
    output.removeAttribute("aria-busy");
    convert.firstChild.textContent = "Convert ";
    converting = false;
    controls();
  }
};

download.onclick = () => {
  if (!resultUrl) return;
  const link = document.createElement("a");
  link.href = resultUrl;
  link.download = sourceFile.name.replace(/\.[^.]+$/, "") + ".svg";
  link.click();
};

fetch("/api/status")
  .then((r) => r.json())
  .then((info) => {
    byId("engine").textContent = info.backend === "mlx" ? "Apple MLX · 8-bit" : "NVIDIA CUDA · FP8";
  })
  .catch(() => status("Could not reach the local app. Check the Pinokio terminal.", true));
