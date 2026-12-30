// The same rules as src/tilscore/score.py. test/score.test.mjs checks that both give the same numbers.
// Maps are Uint8Array on a 1 um/px grid; cells are [x, y, probability] in the same units.
export const EPITHELIUM = 0, STROMA = 1, OTHER = 2;
export const TIL_AREA = 64; // um2 per TIL, from the published TIGER baseline
export const radiusOf = (area) => Math.sqrt(area / Math.PI);

const clampIndex = (v, n) => Math.min(Math.max(Math.floor(v), 0), n - 1);

// Exact Euclidean distance to the nearest pixel where mask is 1 (Felzenszwalb and Huttenlocher, two 1-D passes).
export function distanceTo(mask, w, h) {
  const INF = 1e12, d = new Float64Array(w * h), n = Math.max(w, h);
  const f = new Float64Array(n), v = new Int32Array(n), z = new Float64Array(n + 1);
  for (let i = 0; i < d.length; i++) d[i] = mask[i] ? 0 : INF;
  const pass = (start, step, len) => {
    for (let i = 0; i < len; i++) f[i] = d[start + i * step];
    let k = 0;
    v[0] = 0; z[0] = -Infinity; z[1] = Infinity;
    for (let q = 1; q < len; q++) {
      let s;
      while ((s = (f[q] + q * q - f[v[k]] - v[k] * v[k]) / (2 * q - 2 * v[k])) <= z[k]) k--;
      v[++k] = q; z[k] = s; z[k + 1] = Infinity;
    }
    k = 0;
    for (let q = 0; q < len; q++) {
      while (z[k + 1] < q) k++;
      d[start + q * step] = (q - v[k]) ** 2 + f[v[k]];
    }
  };
  for (let x = 0; x < w; x++) pass(x, w, h);
  for (let y = 0; y < h; y++) pass(y * w, 1, w);
  return d.map(Math.sqrt);
}

export function stromaRegion(tissue, w, h, marginUm = null) {
  const s = new Uint8Array(w * h);
  if (marginUm === null) {
    for (let i = 0; i < s.length; i++) s[i] = tissue[i] === STROMA ? 1 : 0;
    return s;
  }
  const epi = new Uint8Array(w * h);
  let any = false;
  for (let i = 0; i < epi.length; i++) if (tissue[i] === EPITHELIUM) any = epi[i] = 1;
  if (!any) return s;
  const d = distanceTo(epi, w, h);
  for (let i = 0; i < s.length; i++) s[i] = tissue[i] === STROMA && d[i] <= marginUm ? 1 : 0;
  return s;
}

export function footprint(cells, w, h, r) {
  const out = new Uint8Array(w * h), k = Math.ceil(r) + 1, r2 = r * r;
  for (const [x, y] of cells) {
    const x0 = Math.max(Math.trunc(x) - k, 0), x1 = Math.min(Math.trunc(x) + k + 1, w);
    const y0 = Math.max(Math.trunc(y) - k, 0), y1 = Math.min(Math.trunc(y) + k + 1, h);
    for (let j = y0; j < y1; j++) for (let i = x0; i < x1; i++)
      if ((i + 0.5 - x) ** 2 + (j + 0.5 - y) ** 2 <= r2) out[j * w + i] = 1;
  }
  return out;
}

// Everything that does not depend on where the window is. Cheap to redo when a rule changes.
export function prepare({ tissue, w, h, tils, others }, { marginUm = null, area = TIL_AREA, minProb = 0 } = {}) {
  const region = stromaRegion(tissue, w, h, marginUm);
  const inside = (c) => region[clampIndex(c[1], h) * w + clampIndex(c[0], w)] === 1;
  const kept = tils.filter((c) => (c[2] ?? 1) >= minProb && inside(c));
  const cover = footprint(kept, w, h, radiusOf(area));
  const A = new Float64Array((w + 1) * (h + 1)), C = new Float64Array((w + 1) * (h + 1));
  for (let y = 0; y < h; y++) {
    let a = 0, c = 0;
    for (let x = 0; x < w; x++) {
      const i = y * w + x, o = (y + 1) * (w + 1) + x + 1;
      a += region[i]; c += region[i] & cover[i];
      A[o] = A[o - w - 1] + a; C[o] = C[o - w - 1] + c;
    }
  }
  return { w, h, region, cover, A, C, tils: kept, others: others.filter(inside) };
}

const box = (I, w, x0, y0, x1, y1) => I[y1 * (w + 1) + x1] - I[y0 * (w + 1) + x1] - I[y1 * (w + 1) + x0] + I[y0 * (w + 1) + x0];

export function scoreWindow(p, x0 = 0, y0 = 0, x1 = p.w, y1 = p.h) {
  const area = box(p.A, p.w, x0, y0, x1, y1), cov = box(p.C, p.w, x0, y0, x1, y1);
  const count = (cells) => cells.reduce((n, c) => {
    const x = clampIndex(c[0], p.w), y = clampIndex(c[1], p.h);
    return n + (x >= x0 && x < x1 && y >= y0 && y < y1 ? 1 : 0);
  }, 0);
  if (!area) return { coverage: NaN, density: NaN, share: NaN, stromaMm2: 0, nTil: 0, nOther: 0 };
  const nTil = count(p.tils), nOther = count(p.others);
  return { coverage: (100 * cov) / area, density: nTil / (area / 1e6), share: nTil + nOther ? (100 * nTil) / (nTil + nOther) : NaN, stromaMm2: area / 1e6, nTil, nOther };
}

// The score for every place a square window could go. NaN where it would hold too little stroma.
export function sweep(p, side, step = 25, minStroma = 0.1) {
  const s = Math.min(side, p.w, p.h), out = [];
  for (let y = 0; y + s <= p.h; y += step) for (let x = 0; x + s <= p.w; x += step) {
    const a = box(p.A, p.w, x, y, x + s, y + s);
    out.push({ x, y, v: a >= minStroma * s * s ? (100 * box(p.C, p.w, x, y, x + s, y + s)) / a : NaN });
  }
  return out;
}

export function quantile(sorted, q) {
  if (!sorted.length) return NaN;
  const i = (sorted.length - 1) * q, l = Math.floor(i);
  return sorted[l] + (sorted[Math.min(l + 1, sorted.length - 1)] - sorted[l]) * (i - l);
}

export function conformalRange(coverage, halfWidth) {
  const z = Math.sqrt(Math.min(Math.max(coverage, 0), 100));
  return [Math.max(z - halfWidth, 0) ** 2, Math.min(z + halfWidth, 10) ** 2];
}
