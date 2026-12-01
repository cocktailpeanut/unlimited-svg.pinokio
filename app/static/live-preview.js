"use strict";

// Returns an SVG image source for a temporary preview. Keep generated markup
// in an image, never in the page DOM. The downloaded SVG comes from the server.
const livePreviewSVG = (() => {
  const ns = "http://www.w3.org/2000/svg";
  const arity = { M: 2, L: 2, H: 1, V: 1, C: 6, S: 4, Q: 4, T: 2, A: 7, Z: 0 };
  const number = /[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?/y;
  const drawable = "path,polyline,polygon,line,rect,circle,ellipse,image,text,use";

  // Track the last complete segment as well as its endpoint. A number at
  // the end of a streamed attribute may still gain digits or an exponent.
  function geometry(data, points, partial) {
    let i = 0, end = 0, command = points ? "L" : "";
    let x = 0, y = 0, startX = 0, startY = 0, segments = 0;
    function skipSeparators() {
      while (i < data.length && /[\s,]/.test(data[i])) i++;
    }
    while (i < data.length) {
      skipSeparators();
      if (i === data.length) break;
      if (!points && Object.hasOwn(arity, data[i].toUpperCase())) command = data[i++];
      const op = command.toUpperCase();
      if (!Object.hasOwn(arity, op) || (!end && !points && op !== "M")) break;
      const relative = command !== op;
      const args = [];
      for (let j = 0; j < arity[op]; j++) {
        skipSeparators();
        if (op === "A" && (j === 3 || j === 4)) {
          if (data[i] !== "0" && data[i] !== "1") break;
          args.push(Number(data[i++]));
        } else {
          number.lastIndex = i;
          const match = number.exec(data);
          if (!match || (partial && number.lastIndex === data.length) ||
              /[eE]/.test(data.charAt(number.lastIndex))) break;
          args.push(Number(match[0]));
          i = number.lastIndex;
        }
      }
      if (args.length !== arity[op]) break;
      if (op === "Z") {
        x = startX; y = startY; command = "";
      } else if (op === "H") {
        x = (relative ? x : 0) + args[0];
      } else if (op === "V") {
        y = (relative ? y : 0) + args[0];
      } else {
        x = (relative ? x : 0) + args.at(-2);
        y = (relative ? y : 0) + args.at(-1);
        if (op === "M") {
          startX = x; startY = y;
          command = relative ? "l" : "L";
        }
      }
      if (op !== "M") segments++;
      end = i;
    }
    return { end, point: segments > (points ? 1 : 0) ? [x, y] : null };
  }

  // Keep complete attributes, plus the renderable prefix of an open geometry
  // attribute. Later paint/transform attributes take effect as they arrive.
  function partialShape(tag) {
    const name = /^<(path|polyline|polygon)(?=\s)/.exec(tag);
    if (!name) return "";
    const points = name[1] !== "path";
    const attr = /\s+([^\s=<>/]+)\s*=\s*(["'])/y;
    let end = name[0].length, hasGeometry = false;
    while (end < tag.length) {
      attr.lastIndex = end;
      const field = attr.exec(tag);
      if (!field) break;
      const isGeometry = field[1] === (points ? "points" : "d");
      const close = tag.indexOf(field[2], attr.lastIndex);
      if (close < 0) {
        if (isGeometry) {
          const prefix = geometry(tag.slice(attr.lastIndex), points, true);
          if (prefix.point) return tag.slice(0, attr.lastIndex + prefix.end) + field[2] + "/>";
        }
        break;
      }
      hasGeometry ||= isGeometry;
      end = close + 1;
    }
    return hasGeometry ? tag.slice(0, end) + "/>" : "";
  }

  function endpoint(el) {
    const value = key => parseFloat(el.getAttribute(key) || 0);
    switch (el.localName) {
      case "path": return geometry(el.getAttribute("d") || "", false, false).point;
      case "polygon":
      case "polyline": return geometry(el.getAttribute("points") || "", true, false).point;
      case "line": return [value("x2"), value("y2")];
      case "circle": return value("r") > 0 ? [value("cx") + value("r"), value("cy")] : null;
      case "ellipse": return value("rx") > 0 && value("ry") > 0 ? [value("cx") + value("rx"), value("cy")] : null;
      case "text": return el.textContent.trim() ? [value("x"), value("y")] : null;
      case "use": return [value("x"), value("y")];
      default: return value("width") > 0 && value("height") > 0 ?
        [value("x") + value("width"), value("y") + value("height")] : null;
    }
  }

  function hidden(el) {
    if (el.closest("defs,clipPath,mask,pattern,marker,symbol,filter")) return true;
    let visibility = "";
    for (let node = el; node; node = node.parentElement) {
      const presentation = key => node.style?.getPropertyValue(key) || node.getAttribute(key);
      if (presentation("display") === "none" || parseFloat(presentation("opacity")) === 0) return true;
      visibility ||= presentation("visibility");
    }
    return visibility === "hidden" || visibility === "collapse";
  }

  function addPen(el, xy) {
    let position = new DOMPoint(...xy);
    let parent = el;
    while (parent && parent.localName !== "svg") {
      const list = parent.transform?.baseVal;
      for (let i = (list?.numberOfItems || 0) - 1; i >= 0; i--) {
        position = position.matrixTransform(list.getItem(i).matrix);
      }
      parent = parent.parentElement;
    }
    if (!parent || !Number.isFinite(position.x) || !Number.isFinite(position.y)) return;
    const dot = parent.ownerDocument.createElementNS(ns, "circle");
    dot.setAttribute("cx", position.x);
    dot.setAttribute("cy", position.y);
    dot.setAttribute("r", "0.85%");
    dot.setAttribute("fill", "#2768ee");
    dot.setAttribute("stroke", "white");
    dot.setAttribute("stroke-width", "0.3%");
    parent.appendChild(dot);
  }

  return function livePreviewSVG(text) {
    const start = text.search(/<svg(?=[\s/>])/);
    if (start < 0 || /<!DOCTYPE|<!ENTITY/i.test(text)) return null;
    const source = text.slice(start);
    const tag = /<(?:!--[\s\S]*?--|!\[CDATA\[[\s\S]*?\]\]|\?[\s\S]*?\?|\/?([\w:.-]+)(?:[^"'<>]|"[^"]*"|'[^']*')*)>/y;
    const stack = [];
    let i = 0, preview;
    while (i < source.length) {
      const next = source.indexOf("<", i);
      if (next < 0) { i = source.length; break; }
      tag.lastIndex = next;
      const match = tag.exec(source);
      if (!match) { preview = source.slice(0, next) + partialShape(source.slice(next)); break; }
      if (match[1]) {
        if (match[0].startsWith("</")) {
          if (stack.pop() !== match[1]) return null;
        } else if (!match[0].endsWith("/>")) stack.push(match[1]);
      }
      i = tag.lastIndex;
      if (!stack.length) break;
    }
    preview ??= source.slice(0, i);
    for (const name of stack.reverse()) preview += "</" + name + ">";
    if (!/\sxmlns\s*=/.test(preview.slice(0, preview.indexOf(">")))) {
      preview = preview.replace(/^<svg\b/, '<svg xmlns="' + ns + '"');
    }
    const doc = new DOMParser().parseFromString(preview, "image/svg+xml");
    const root = doc.documentElement;
    if (root.namespaceURI !== ns || root.localName !== "svg" || doc.querySelector("parsererror")) return null;
    const shapes = root.querySelectorAll(drawable);
    for (let j = shapes.length - 1; j >= 0; j--) {
      const shape = shapes[j];
      if (shape.namespaceURI !== ns || hidden(shape)) continue;
      const xy = endpoint(shape);
      if (!xy) continue;
      addPen(shape, xy);
      return new XMLSerializer().serializeToString(root);
    }
    return null;
  };
})();
