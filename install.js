module.exports = {
  // The connect preset provides hf and uv without provisioning CUDA compilers.
  requires: { bundle: process.platform === "darwin" ? "ai" : "connect" },
  run: [{
    method: "shell.run",
    params: {
      path: "app",
      venv: "env",
      venv_python: "3.12",
      env: {
        SVG_GPU: "{{gpu}}",
        SVG_GPU_TARGET: "{{kernel.gpu_target || ''}}",
        SVG_GPU_DRIVER: "{{kernel.gpu_driver || ''}}"
      },
      message: "python -u setup_backend.py"
    }
  }]
}
