#!/usr/bin/env bash
# AX-WEB-SIZE-CONTROLS check: drives web/app.js (stub DOM) through
# aspect-resolution and sync-default edit sequences and asserts the
# derived W/H fields and select sync. Server API is covered by
# test_server.py; this script covers only the size controls.
# Usage: bash web/check-size-controls.sh aspect-resolution|sync-default
set -u
cd "$(dirname "$0")/.." || exit 1
MODE="${1:-}"
case "$MODE" in
  aspect-resolution|sync-default) ;;
  *) echo "usage: $0 aspect-resolution|sync-default" >&2; exit 2 ;;
esac
command -v node >/dev/null 2>&1 || { echo "node not found on PATH" >&2; exit 2; }

MODE="$MODE" node <<'NODE_EOF'
const fs = require("fs");
const vm = require("vm");
const mode = process.env.MODE;

const defaults = {
  "dim-width": "512",
  "dim-height": "512",
  "aspect-preset": "1:1",
  "resolution-preset": "512",
};
const elements = new Map();
function makeElement(id) {
  return {
    id,
    value: defaults[id] || "",
    disabled: false,
    checked: false,
    hidden: false,
    textContent: "",
    dataset: {},
    style: {},
    listeners: {},
    addEventListener(type, fn) { this.listeners[type] = fn; },
    focus() {},
    appendChild() {},
    replaceChildren() {},
    setAttribute() {},
    showModal() {},
    close() {},
  };
}
const documentStub = {
  getElementById(id) {
    if (!elements.has(id)) elements.set(id, makeElement(id));
    return elements.get(id);
  },
  createElement() { return makeElement("created"); },
};
const sandbox = {
  document: documentStub,
  console,
  setTimeout, clearTimeout, setInterval, clearInterval,
  performance,
  AbortController,
  fetch: async () => ({
    ok: true,
    json: async () => ({ status: "ready", weights: "test", enhance_available: true }),
  }),
};
sandbox.window = sandbox;
vm.createContext(sandbox);
vm.runInContext(fs.readFileSync("web/app.js", "utf8"), sandbox, { filename: "web/app.js" });

let failures = 0;
function check(label, actual, expected) {
  const a = JSON.stringify(actual);
  const e = JSON.stringify(expected);
  if (a === e) {
    console.log("ok   " + label + " = " + a);
  } else {
    failures += 1;
    console.log("FAIL " + label + ": expected " + e + ", got " + a);
  }
}
function fire(id, type) {
  const el = elements.get(id);
  if (!el || typeof el.listeners[type] !== "function") {
    failures += 1;
    console.log("FAIL no " + type + " listener on #" + id);
    return;
  }
  el.listeners[type]();
}
function dims() {
  return [elements.get("dim-width").value, elements.get("dim-height").value];
}
function selects() {
  return [elements.get("aspect-preset").value, elements.get("resolution-preset").value];
}

check("initial dims", dims(), ["512", "512"]);
check("initial selects", selects(), ["1:1", "512"]);

if (mode === "aspect-resolution") {
  elements.get("aspect-preset").value = "16:9";
  fire("aspect-preset", "change");
  check("16:9 keeps 512 long edge", dims(), ["512", "288"]);

  elements.get("resolution-preset").value = "1024";
  fire("resolution-preset", "change");
  check("1024 keeps 16:9", dims(), ["1024", "576"]);

  elements.get("aspect-preset").value = "9:16";
  fire("aspect-preset", "change");
  check("9:16 keeps 1024 long edge", dims(), ["576", "1024"]);

  elements.get("resolution-preset").value = "2048";
  fire("resolution-preset", "change");
  check("2048 keeps 9:16", dims(), ["1152", "2048"]);

  elements.get("aspect-preset").value = "21:9";
  fire("aspect-preset", "change");
  check("21:9 keeps 2048 long edge", dims(), ["2048", "880"]);
  check("21:9 stays selected", selects(), ["21:9", "2048"]);
} else {
  const w = elements.get("dim-width");
  const h = elements.get("dim-height");
  w.value = "800"; h.value = "600";
  fire("dim-height", "input");
  check("800x600 selects", selects(), ["4:3", "custom"]);

  w.value = "1024"; h.value = "1024";
  fire("dim-width", "input");
  check("1024x1024 selects", selects(), ["1:1", "1024"]);

  w.value = "1000"; h.value = "700";
  fire("dim-height", "input");
  check("1000x700 selects", selects(), ["custom", "custom"]);

  fire("btn-swap-dims", "click");
  check("swap dims", dims(), ["700", "1000"]);
  check("swap selects", selects(), ["custom", "custom"]);
}

if (failures > 0) {
  console.log("FAIL " + mode + ": " + failures + " check(s) failed");
  process.exit(1);
}
console.log("PASS " + mode);
NODE_EOF
