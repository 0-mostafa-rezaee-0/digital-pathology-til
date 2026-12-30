// Runs the real index.html and app.mjs in jsdom, with stand-ins for drawing, and works the controls.
// It checks logic and wording. It cannot check how the page looks.
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { JSDOM } from "jsdom";
import { PNG } from "./png.mjs";

const root = new URL("../public/", import.meta.url), read = (p) => readFileSync(new URL(p, root));
const dom = new JSDOM(read("index.html").toString().replace(/<script type="module".*?<\/script>/, ""), { url: "https://example.test/", pretendToBeVisual: true });
const { window } = dom, calls = [];
const sizes = JSON.parse(read("data/cases.json")).cases;

class FakeImage {
  async decode() {
    const f = this.src.replace("https://example.test/", "");
    if (f.endsWith(".png")) { const p = PNG(read(f)); Object.assign(this, { width: p.w, height: p.h, grey: p.grey }); }
    else { const c = sizes.find((x) => f.includes(x.id)); Object.assign(this, { width: 2 * c.w, height: 2 * c.h }); }
    this.naturalWidth = this.width; this.naturalHeight = this.height;
  }
}
window.HTMLCanvasElement.prototype.getContext = function () {
  const canvas = this;
  return new Proxy({}, {
    get(t, k) {
      if (k === "drawImage") return (im) => { canvas.last = im; };
      if (k === "getImageData") return (x, y, w, h) => { const d = new Uint8ClampedArray(4 * w * h); if (canvas.last.grey) canvas.last.grey.forEach((v, i) => (d[4 * i] = v)); return { width: w, height: h, data: d }; };
      if (k === "createImageData") return (w, h) => ({ data: new Uint8ClampedArray(4 * w * h) });
      return k in t ? t[k] : (...a) => calls.push([k, a]);
    },
    set(t, k, v) { t[k] = v; return true; },
  });
};
Object.assign(globalThis, { window, document: window.document, Image: FakeImage, getComputedStyle: () => ({ getPropertyValue: () => "#123456" }), matchMedia: () => ({ addEventListener() {} }), innerWidth: 1200, fetch: async (u) => ({ json: async () => JSON.parse(read(u)) }) });
await import("../public/app.mjs");

const $ = (id) => window.document.getElementById(id), text = (id) => $(id).textContent;
const set = (id, v) => { $(id).value = v; $(id).dispatchEvent(new window.Event("input")); };

test("opens on a square of the third region with a score", () => {
  assert.equal(window.document.body.dataset.ready, "1");
  assert.match(text("where"), /200 × 200/);
  assert.match(text("score"), /^\d+(\.\d)?%$/);
  assert.match(text("range"), /No error range is shown for one square/);
  assert.equal($("cases").children.length, 6);
});

test("the whole region shows a range only under the original rules", () => {
  set("mode", "whole");
  assert.match(text("range"), /Likely range .* set on \d+ patients/);
  set("foot", "128");
  assert.match(text("range"), /No error range is shown, because/);
  set("foot", "64");
  assert.match(text("range"), /Likely range/);
  set("source", "labels");
  assert.match(text("range"), /no computer error/);
  assert.equal($("prob").disabled, true);
  $("reset").click();
  assert.equal($("mode").value, "window");
  assert.equal($("source").value, "computer");
});

test("a larger footprint raises the score and a higher threshold lowers it", () => {
  set("mode", "whole");
  const v = () => parseFloat(text("score")), a = v();
  set("foot", "160"); assert.ok(v() > a);
  $("reset").click(); set("mode", "whole"); set("prob", "0.7"); assert.ok(v() < a);
  $("reset").click();
});

test("the hottest spot matches the end of the histogram, and arrow keys move away from it", () => {
  $("hot").click();
  const hot = text("score");
  assert.ok(text("histtext").includes(`hottest spot gives ${hot}`), text("histtext"));
  const before = text("area") + text("density");
  for (const key of ["ArrowLeft", "ArrowUp", "ArrowRight", "ArrowRight", "ArrowDown", "ArrowDown"]) $("stage").dispatchEvent(new window.KeyboardEvent("keydown", { key, cancelable: true }));
  assert.notEqual(text("area") + text("density"), before);
});

test("changing region changes the caption, and the results table is filled", async () => {
  $("cases").children[5].click();
  await new Promise((r) => setTimeout(r, 1500));
  assert.match(text("caption"), /Very many immune cells/);
  assert.equal($("cases").children[5].getAttribute("aria-pressed"), "true");
  assert.equal($("results").querySelectorAll("tr").length, 10);
  assert.match(text("trust"), /it fails/);
  assert.doesNotMatch($("results").textContent + text("trust") + text("people"), /undefined|NaN/);
});
