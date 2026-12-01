module.exports = {
  requires: { bundle: "ai" },
  run: [{
    method: "shell.run",
    params: {
      path: "app",
      venv: "env",
      venv_python: "3.12",
      build: true,
      env: {
        SVG_GPU: "{{gpu}}",
        SVG_GPU_TARGET: "{{kernel.gpu_target || ''}}",
        SVG_GPU_DRIVER: "{{kernel.gpu_driver || ''}}"
      },
      message: "python -u setup_backend.py"
    }
  }]
}
