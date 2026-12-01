const fs = require("fs")
const path = require("path")

// Read at Start so an Update takes effect without restarting Pinokio.
module.exports = () => {
  const marker = path.join(__dirname, "app", "env", "ready")
  const backend = fs.existsSync(marker) ? fs.readFileSync(marker, "utf8").trim() : ""
  const venv = /^comfy-cu(126|128|130)$/.test(backend) ? "env/" + backend : "env"
  return {
    daemon: true,
    run: [{
      method: "shell.run",
      params: {
        path: "app",
        venv,
        message: "python -u server.py",
        on: [{
          event: "/(http:\\/\\/[0-9.:]+)/",
          done: true
        }]
      }
    }, {
      method: "local.set",
      params: { url: "{{input.event[1]}}" }
    }]
  }
}
