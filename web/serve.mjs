// Small local server that sends the same headers as Vercel, read from vercel.json.
import { createServer } from "node:http";
import { readFileSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { extname, normalize } from "node:path";
const type = { ".html": "text/html", ".mjs": "text/javascript", ".css": "text/css", ".json": "application/json", ".jpg": "image/jpeg", ".png": "image/png", ".wasm": "application/wasm", ".svg": "image/svg+xml" };
const headers = Object.fromEntries(JSON.parse(readFileSync("vercel.json")).headers[0].headers.map((h) => [h.key, h.value]));
const port = Number(process.env.PORT || 8080);
createServer(async (q, r) => {
  const p = normalize(decodeURIComponent(new URL(q.url, "http://x").pathname)).replace(/^(\.\.[/\\])+/, "");
  try {
    const b = await readFile("dist" + (p.endsWith("/") ? p + "index.html" : p));
    r.writeHead(200, { "Content-Type": type[extname(p)] || (p.endsWith("/") ? "text/html" : "application/octet-stream"), ...headers });
    r.end(b);
  } catch { r.writeHead(404); r.end("not found"); }
}).listen(port, "127.0.0.1", () => console.log(`http://localhost:${port}`));
