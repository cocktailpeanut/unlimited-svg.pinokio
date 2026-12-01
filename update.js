module.exports = {
  run: [{
    method: "shell.run",
    params: {
      shell: "bash",
      message: "if git rev-parse --abbrev-ref '@{upstream}' >/dev/null 2>&1; then git pull --ff-only; else echo 'Local project has no tracking branch. Refreshing installed dependencies.'; fi"
    }
  }, {
    method: "script.start",
    params: { uri: "install.js" }
  }]
}
