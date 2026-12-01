module.exports = {
  requires: { bundle: "ai" },
  run: [{
    method: "shell.run",
    params: {
      path: "app",
      venv: "env",
      venv_python: "3.12",
      message: "python -u setup_backend.py"
    }
  }]
}
