// Runs the network on the visitor's own image, inside the browser. The image is never uploaded anywhere.
import * as ort from "./ort/ort.wasm.min.mjs";
ort.env.wasm.wasmPaths = new URL("./ort/", import.meta.url).href;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
const TILE = 512, OVERLAP = 96, MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
let session;

export function starts(len) {
  if (len <= TILE) return [0];
  const v = new Set();
  for (let s = 0; s < len - TILE + (TILE - OVERLAP); s += TILE - OVERLAP) { const y = Math.min(s, len - TILE); v.add(y - (y % 2)); }
  return [...v].sort((a, b) => a - b);
}

export function peaks(heat, w, h, threshold, r = 3) {
  const out = [], off = [];
  for (let j = -r; j <= r; j++) for (let i = -r; i <= r; i++) if (i * i + j * j <= r * r) off.push([i, j]);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const v = heat[y * w + x];
    if (v < threshold) continue;
    let top = true;
    for (const [i, j] of off) {
      const a = x + i, b = y + j;
      if (a >= 0 && b >= 0 && a < w && b < h && heat[b * w + a] > v) { top = false; break; }
    }
    if (top) out.push([x + 0.5, y + 0.5, v]);
  }
  return out;
}

self.onmessage = async ({ data: { rgba, W, H, settings } }) => {
  try {
    if (!session) {
      self.postMessage({ step: "Loading the model" });
      session = await ort.InferenceSession.create(new URL("./model/tilnet.onnx", import.meta.url).href, { executionProviders: ["wasm"] });
    }
    const pw = Math.max(TILE, W + (W % 2)), ph = Math.max(TILE, H + (H % 2));
    const reflect = (v, n) => { if (n === 1) return 0; const p = 2 * (n - 1); v = v % p; return v < n ? v : p - v; };
    const w = pw / 2, h = ph / 2, acc = Array.from({ length: 5 }, () => new Float32Array(w * h)), wt = new Float32Array(w * h);
    const xs = starts(pw), ys = starts(ph), n = TILE / 2, edge = OVERLAP / 4;
    const ramp = (i) => Math.min(i + 1, n - i, edge) / edge;
    let done = 0;
    for (const y0 of ys) for (const x0 of xs) {
      const t = new Float32Array(3 * TILE * TILE);
      for (let y = 0; y < TILE; y++) for (let x = 0; x < TILE; x++) {
        const s = 4 * (reflect(y0 + y, H) * W + reflect(x0 + x, W));
        for (let c = 0; c < 3; c++) t[c * TILE * TILE + y * TILE + x] = (rgba[s + c] / 255 - MEAN[c]) / STD[c];
      }
      const o = (await session.run({ rgb: new ort.Tensor("float32", t, [1, 3, TILE, TILE]) })).maps.data, N = n * n;
      for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
        const i = y * n + x, k = (y0 / 2 + y) * w + x0 / 2 + x, g = ramp(y) * ramp(x);
        const e = [Math.exp(o[i]), Math.exp(o[N + i]), Math.exp(o[2 * N + i])], s = e[0] + e[1] + e[2];
        for (let c = 0; c < 3; c++) acc[c][k] += (g * e[c]) / s;
        for (let c = 3; c < 5; c++) acc[c][k] += g / (1 + Math.exp(-o[c * N + i]));
        wt[k] += g;
      }
      self.postMessage({ step: `Reading the tissue, part ${++done} of ${xs.length * ys.length}`, fraction: done / (xs.length * ys.length) });
    }
    const ow = Math.ceil(W / 2), oh = Math.ceil(H / 2), tissue = new Uint8Array(ow * oh), til = new Float32Array(ow * oh), oth = new Float32Array(ow * oh);
    for (let y = 0; y < oh; y++) for (let x = 0; x < ow; x++) {
      const k = y * w + x, i = y * ow + x, a = acc[0][k], b = acc[1][k], c = acc[2][k];
      tissue[i] = a >= b && a >= c ? 0 : b >= c ? 1 : 2;
      til[i] = acc[3][k] / wt[k]; oth[i] = acc[4][k] / wt[k];
    }
    self.postMessage({ result: { tissue, w: ow, h: oh, tils: peaks(til, ow, oh, settings.til_threshold), others: peaks(oth, ow, oh, settings.other_threshold) } });
  } catch (e) {
    self.postMessage({ error: String(e?.message || e) });
  }
};
