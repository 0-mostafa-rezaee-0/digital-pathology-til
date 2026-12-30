import test from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { PNG } from "./png.mjs";
import { STROMA, EPITHELIUM, distanceTo, prepare, scoreWindow, sweep, quantile, conformalRange } from "../public/score.mjs";

const near = (a, b, tol, what) => assert.ok(Math.abs(a - b) <= tol, `${what}: ${a} against ${b}`);

test("distance transform equals brute force", () => {
  const w = 23, h = 17, m = new Uint8Array(w * h);
  for (const i of [5, 60, 200, 333]) m[i] = 1;
  const d = distanceTo(m, w, h);
  for (let i = 0; i < d.length; i++) {
    let b = Infinity;
    for (let j = 0; j < m.length; j++) if (m[j]) b = Math.min(b, Math.hypot((i % w) - (j % w), Math.floor(i / w) - Math.floor(j / w)));
    near(d[i], b, 1e-9, "distance " + i);
  }
});

test("no stroma means no score, not zero", () => {
  const p = prepare({ tissue: new Uint8Array(100).fill(EPITHELIUM), w: 10, h: 10, tils: [[3, 3]], others: [] });
  assert.ok(Number.isNaN(scoreWindow(p).coverage));
});

test("cells in tumor nests are left out", () => {
  const t = new Uint8Array(10000).fill(STROMA);
  for (let i = 0; i < t.length; i++) if (i % 100 < 50) t[i] = EPITHELIUM;
  assert.equal(scoreWindow(prepare({ tissue: t, w: 100, h: 100, tils: [[20, 50], [80, 50]], others: [] })).nTil, 1);
});

test("conformal range brackets the score and stays inside 0 to 100", () => {
  const [lo, hi] = conformalRange(4, 1);
  near(lo, 1, 1e-9, "low"); near(hi, 9, 1e-9, "high");
  assert.deepEqual(conformalRange(0.2, 1)[0], 0);
  assert.equal(conformalRange(99, 3)[1], 100);
});

test("page and Python give the same scores on every demo case", () => {
  const all = JSON.parse(readFileSync(new URL("parity.json", import.meta.url)));
  const info = JSON.parse(readFileSync(new URL("../public/data/cases.json", import.meta.url)));
  assert.equal(all.length, 24);
  for (const q of all) {
    const c = info.cases.find((x) => x.id === q.case), data = JSON.parse(readFileSync(new URL(`../public/data/${q.case}.json`, import.meta.url)))[q.source];
    const px = PNG(readFileSync(new URL(`../public/data/${q.case}_${q.source}.png`, import.meta.url)));
    assert.equal(px.w, c.w); assert.equal(px.h, c.h);
    const tissue = px.grey.map((v) => Math.round(v / 100));
    const p = prepare({ tissue, w: c.w, h: c.h, ...data }, { marginUm: q.margin, minProb: q.source === "computer" ? info.settings.til_threshold : 0 });
    const s = scoreWindow(p), W = q.window, r = scoreWindow(p, W.x0, W.y0, W.x1, W.y1), name = `${q.case} ${q.source} ${q.margin}`;
    [s.coverage, s.density, s.share, s.stromaMm2].forEach((v, i) => near(v, q.whole[i], 1e-6 * Math.max(1, q.whole[i]), name + " whole " + i));
    near(r.stromaMm2, W.stroma_mm2, 1e-9, name + " window area");
    if (W.density !== null) near(r.density, W.density, 1e-6, name + " window density");
    if (q.sweep200) {
      const v = sweep(p, 200).map((x) => x.v).filter(Number.isFinite).sort((a, b) => a - b);
      assert.equal(v.length, q.sweep200[3]);
      [0.05, 0.5, 0.95].forEach((k, i) => near(quantile(v, k), q.sweep200[i], 1e-6, name + " sweep " + k));
    }
  }
});

test("the page ships the same model that was evaluated", () => {
  const h = (f) => createHash("sha256").update(readFileSync(new URL(f, import.meta.url))).digest("hex");
  assert.ok(existsSync(new URL("../../models/tilnet.onnx", import.meta.url)));
  assert.equal(h("../public/model/tilnet.onnx"), h("../../models/tilnet.onnx"));
});
