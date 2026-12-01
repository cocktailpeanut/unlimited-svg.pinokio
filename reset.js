module.exports = {
  run: ["app/env", "app/models"].map(path => ({
    method: "fs.rm",
    when: "{{exists('" + path + "')}}",
    params: { path }
  }))
}
