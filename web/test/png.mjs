// Just enough PNG reading for the tests: 8-bit grayscale, no interlacing.
import { inflateSync } from "node:zlib";
export function PNG(buf) {
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20), depth = buf[24], color = buf[25], parts = [];
  if (depth !== 8 || color !== 0) throw new Error(`unexpected PNG type ${depth}/${color}`);
  for (let p = 8; p < buf.length; ) {
    const n = buf.readUInt32BE(p);
    if (buf.toString("latin1", p + 4, p + 8) === "IDAT") parts.push(buf.subarray(p + 8, p + 8 + n));
    p += 12 + n;
  }
  const raw = inflateSync(Buffer.concat(parts)), grey = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    const f = raw[y * (w + 1)];
    for (let x = 0; x < w; x++) {
      const a = x ? grey[y * w + x - 1] : 0, b = y ? grey[(y - 1) * w + x] : 0, c = x && y ? grey[(y - 1) * w + x - 1] : 0, t = a + b - c;
      const pa = Math.abs(t - a), pb = Math.abs(t - b), pc = Math.abs(t - c);
      grey[y * w + x] = raw[y * (w + 1) + 1 + x] + [0, a, b, (a + b) >> 1, pa <= pb && pa <= pc ? a : pb <= pc ? b : c][f];
    }
  }
  return { w, h, grey };
}
