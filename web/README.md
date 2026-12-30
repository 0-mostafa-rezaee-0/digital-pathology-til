# web

A static page. The network runs inside the visitor's browser, so no server and no upload is involved.

```bash
npm ci
npm start      # builds dist/ and serves it on http://localhost:8080
npm test       # needs Node 20 or later
```

| Path | Job |
| --- | --- |
| `public/index.html`, `style.css`, `app.mjs` | The page |
| `public/score.mjs` | The scoring rule, the same as `src/tilscore/score.py` |
| `public/infer.worker.mjs` | Runs the network on the visitor's own image |
| `public/data`, `public/model` | Written by `scripts/08_export_web.py` |
| `build.mjs`, `serve.mjs` | Copy files to `dist/`, serve them locally |
| `vercel.json` | Build steps and security headers |
