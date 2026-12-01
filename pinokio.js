module.exports = {
  version: "7.0",
  title: "Unlimited SVG",
  description: "Convert a raster image into an editable SVG on your computer.",
  icon: "app/static/mark.svg",
  menu: async (kernel, info) => {
    for (const [script, text] of [["reset", "Resetting"], ["update", "Updating"], ["install", "Installing"]]) {
      if (info.running(script + ".js")) {
        return [{ default: true, icon: "fa-solid fa-terminal", text, href: script + ".js" }]
      }
    }
    if (info.running("start.js")) {
      const url = info.local("start.js")?.url
      const terminal = { default: !url, icon: "fa-solid fa-terminal", text: "Terminal", href: "start.js" }
      return url ? [{ default: true, icon: "fa-solid fa-arrow-up-right-from-square", text: "Open Web UI", href: url }, terminal] : [terminal]
    }
    const install = { icon: "fa-solid fa-download", text: "Install", href: "install.js" }
    const reset = { icon: "fa-solid fa-rotate-left", text: "Reset", href: "reset.js", confirm: "Remove the installed environment and model files?" }
    if (!info.exists("app/env/ready")) {
      return [{ ...install, default: true }, ...(info.exists("app/env") ? [reset] : [])]
    }
    return [
      { default: true, icon: "fa-solid fa-play", text: "Start", href: "start.js" },
      { icon: "fa-solid fa-arrows-rotate", text: "Update", href: "update.js" },
      install, reset
    ]
  }
}
