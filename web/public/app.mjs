import { STROMA, EPITHELIUM, prepare, scoreWindow, sweep, quantile, conformalRange, TIL_AREA } from "./score.mjs";

const $ = (id) => document.getElementById(id);
const pct = (v) => (Number.isFinite(v) ? (v < 10 ? v.toFixed(1) : v.toFixed(0)) + "%" : "–");
const num = (v) => (Number.isFinite(v) ? Math.round(v).toLocaleString("en-US") : "–");
const info = await (await fetch("data/cases.json")).json();
const defaults = { side: 200, prob: info.settings.til_threshold, foot: TIL_AREA, margin: "", mode: "window" };
let scene, prep, places, win = { x: 0, y: 0 }, drag = null, token = 0;

// ---------- loading ----------
async function bitmap(url) {
  const im = new Image();
  im.src = url;
  await im.decode();
  return im;
}
function pixels(im) {
  const c = document.createElement("canvas");
  c.width = im.naturalWidth || im.width; c.height = im.naturalHeight || im.height;
  const g = c.getContext("2d", { willReadFrequently: true });
  g.drawImage(im, 0, 0);
  return g.getImageData(0, 0, c.width, c.height);
}
async function classes(url) {
  const p = pixels(await bitmap(url)), out = new Uint8Array(p.width * p.height);
  for (let i = 0; i < out.length; i++) out[i] = Math.round(p.data[4 * i] / 100);
  return out;
}
async function openCase(c) {
  const mine = ++token;
  const [im, a, b, cells] = await Promise.all([bitmap(`data/${c.id}.jpg`), classes(`data/${c.id}_computer.png`), classes(`data/${c.id}_labels.png`), fetch(`data/${c.id}.json`).then((r) => r.json())]);
  if (mine !== token) return;
  show({ id: c.id, title: c.title, image: im, w: c.w, h: c.h, sources: { computer: { tissue: a, ...cells.computer }, labels: { tissue: b, ...cells.labels } }, caption: `${c.title}. Breast cancer from the public TCGA archive (${c.patient}), from a hospital the network never saw in training.` });
}
function show(s) {
  scene = s;
  $("source").disabled = !s.sources.labels;
  if (!s.sources.labels) $("source").value = "computer";
  for (const b of $("cases").children) b.setAttribute("aria-pressed", String(b.dataset.id === s.id));
  $("side").max = Math.min(450, Math.floor(Math.min(s.w, s.h) / 25) * 25);
  const t = $("tissue"), o = $("overlay");
  t.width = o.width = 2 * s.w; t.height = o.height = 2 * s.h;
  t.getContext("2d").drawImage(s.image, 0, 0, t.width, t.height);
  $("caption").textContent = s.caption;
  $("scale").textContent = `picture is ${(s.w / 1000).toFixed(2)} × ${(s.h / 1000).toFixed(2)} mm`;
  const side = +$("side").value;
  win = { x: Math.round((s.w - side) / 2), y: Math.round((s.h - side) / 2) };
  rules();
}

// ---------- computing ----------
const side = () => Math.min(+$("side").value, scene.w, scene.h);
function rules() {
  const s = scene.sources[$("source").value];
  const computer = $("source").value === "computer";
  $("prob").disabled = !computer;
  prep = prepare({ tissue: s.tissue, w: scene.w, h: scene.h, tils: s.tils, others: s.others }, { marginUm: $("margin").value ? +$("margin").value : null, area: +$("foot").value, minProb: computer ? +$("prob").value : 0 });
  $("probout").textContent = computer ? Math.round(100 * $("prob").value) + "%" : "not used";
  $("footout").textContent = $("foot").value + " µm²";
  windows();
}
function windows() {
  $("sideout").textContent = side() + " µm";
  places = sweep(prep, side()).filter((p) => Number.isFinite(p.v));
  places.sorted = places.map((p) => p.v).sort((a, b) => a - b);
  $("hot").disabled = !places.length;
  move(win.x, win.y);
}
function move(x, y) {
  const s = side();
  win = { x: Math.round(Math.min(Math.max(x, 0), scene.w - s)), y: Math.round(Math.min(Math.max(y, 0), scene.h - s)) };
  render();
}
const standard = () => +$("foot").value === defaults.foot && $("margin").value === "" && Math.abs($("prob").value - defaults.prob) < 0.011 && $("source").value === "computer";

function render() {
  const whole = $("mode").value === "whole", s = side();
  const r = whole ? scoreWindow(prep) : scoreWindow(prep, win.x, win.y, win.x + s, win.y + s);
  const all = whole ? r : scoreWindow(prep);
  $("where").textContent = whole ? "Whole region" : `This square, ${s} × ${s} µm`;
  $("score").textContent = pct(r.coverage);
  $("density").textContent = num(r.density);
  $("share").textContent = pct(r.share);
  $("area").textContent = r.stromaMm2.toFixed(3) + " mm²";
  if (!r.stromaMm2) $("range").textContent = "There is no stroma here, so there is no score. A missing score is not a zero.";
  else if (scene.id === "own") $("range").textContent = "No error range is shown for your own image. It was measured on other patients, and it need not hold here.";
  else if (whole && standard()) {
    const [lo, hi] = conformalRange(r.coverage, info.conformal.half_width);
    $("range").textContent = `Likely range ${pct(lo)} to ${pct(hi)}: how far the computer usually is from the reference labels, set on ${info.conformal.n} patients.`;
  } else if (whole) $("range").textContent = $("source").value === "labels" ? "Read from the reference labels, so there is no computer error to show here." : "No error range is shown, because it was only measured for the original rules.";
  else $("range").textContent = `The whole region scores ${pct(all.coverage)}. No error range is shown for one square, because it was only measured for whole regions.`;
  stage.dataset.mode = $("mode").value;
  clearTimeout(render.say);
  render.say = setTimeout(() => ($("say").textContent = `${$("where").textContent}: ${pct(r.coverage)} of the stroma covered.`), 600);
  histogram(whole ? NaN : r.coverage, all.coverage);
  draw(whole);
}

// ---------- drawing ----------
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
let layer = { key: null, canvas: null };
function tissueLayer() {
  const key = scene.id + $("source").value + $("margin").value + css("--stroma");
  if (layer.key === key) return layer.canvas;
  const { w, h, region } = prep, t = scene.sources[$("source").value].tissue, c = document.createElement("canvas");
  c.width = w; c.height = h;
  const g = c.getContext("2d"), d = g.createImageData(w, h), S = rgb(css("--stroma")), E = rgb(css("--tumor"));
  for (let i = 0; i < t.length; i++) {
    const q = t[i] === STROMA && region[i] ? S : t[i] === EPITHELIUM ? E : [90, 90, 90];
    const x = i % w, edge = (x + 1 < w && t[i + 1] !== t[i]) || (i + w < t.length && t[i + w] !== t[i]);
    d.data.set([...q, edge ? 255 : t[i] === STROMA && region[i] ? 70 : t[i] === EPITHELIUM ? 78 : 130], 4 * i);
  }
  g.putImageData(d, 0, 0);
  layer = { key, canvas: c };
  return c;
}
function draw(whole) {
  const o = $("overlay"), g = o.getContext("2d"), k = 2, s = side();
  g.clearRect(0, 0, o.width, o.height);
  g.imageSmoothingEnabled = false;
  if ($("showtissue").checked) g.drawImage(tissueLayer(), 0, 0, o.width, o.height);
  if ($("showcells").checked) {
    const r = Math.sqrt(+$("foot").value / Math.PI) * k * 0.75;
    g.lineWidth = 1.5; g.strokeStyle = "#111"; g.fillStyle = "rgba(255,229,0,.85)";
    g.beginPath();
    for (const [x, y] of prep.tils) { g.moveTo(x * k + r, y * k); g.arc(x * k, y * k, r, 0, 7); }
    g.fill(); g.stroke();
  }
  if (!whole) {
    g.fillStyle = "rgba(0,0,0,.34)";
    g.beginPath(); g.rect(0, 0, o.width, o.height); g.rect(win.x * k, win.y * k, s * k, s * k); g.fill("evenodd");
    g.strokeStyle = "#fff"; g.lineWidth = 6; g.strokeRect(win.x * k, win.y * k, s * k, s * k);
    g.strokeStyle = "#111"; g.lineWidth = 2; g.strokeRect(win.x * k, win.y * k, s * k, s * k);
  }
}
function tips(root) {
  const t = $("tip");
  for (const e of root.querySelectorAll("[data-tip]")) {
    e.addEventListener("pointermove", (p) => { t.hidden = false; t.textContent = e.dataset.tip; t.style.left = Math.min(p.clientX + 12, innerWidth - 250) + "px"; t.style.top = p.clientY + 14 + "px"; });
    e.addEventListener("pointerleave", () => (t.hidden = true));
  }
}
function histogram(now, all) {
  const v = places.sorted;
  if (v.length < 5) { $("hist").innerHTML = ""; $("histtext").textContent = "Too few places hold enough stroma for a square of this size."; return; }
  const W = 300, H = 118, base = 92, top = Math.max(10, Math.ceil(v.at(-1) / 10) * 10), step = top / 20, n = Array(20).fill(0);
  for (const q of v) n[Math.min(19, Math.floor(q / step))]++;
  const m = Math.max(...n), X = (q) => (q / top) * W;
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Histogram of the score over every window position">`;
  n.forEach((c, i) => {
    const h = Math.max(3, (c / m) * (base - 16)), a = (i * step).toFixed(0), b = ((i + 1) * step).toFixed(0);
    if (c) s += `<rect class="bar${now >= i * step && (now < (i + 1) * step || i === 19) ? " on" : ""}" x="${X(i * step) + 1}" y="${base - h}" width="${W / 20 - 2}" height="${h}" rx="2" data-tip="${c} of ${v.length} places score ${a} to ${b}%"/>`;
  });
  s += `<line class="axis" x1="0" x2="${W}" y1="${base}" y2="${base}"/>`;
  for (const q of [0, top / 2, top]) s += `<text x="${X(q)}" y="${base + 14}" text-anchor="${q === 0 ? "start" : q === top ? "end" : "middle"}">${q}%</text>`;
  if (Number.isFinite(all)) s += `<line class="now" x1="${X(all)}" x2="${X(all)}" y1="12" y2="${base}"/><text class="strong" x="${Math.min(Math.max(X(all), 34), W - 34)}" y="9" text-anchor="middle">whole region</text>`;
  $("hist").innerHTML = s + "</svg>";
  tips($("hist"));
  $("histtext").textContent = `9 in 10 places give a score between ${pct(quantile(v, 0.05))} and ${pct(quantile(v, 0.95))}. The hottest spot gives ${pct(v.at(-1))}. The guideline asks for the average, not the hottest spot.`;
}

// ---------- the visitor's own image ----------
let worker;
$("file").addEventListener("change", () => { if ($("file").files.length) { $("own").hidden = false; $("mpp").focus(); } });
$("own").addEventListener("submit", async (e) => {
  e.preventDefault();
  const f = $("file").files[0], mpp = +$("mpp").value;
  if (!f || !(mpp > 0)) return;
  const busy = (t, v) => { $("busy").hidden = false; $("busytext").textContent = t; if (v !== undefined) $("busybar").value = v; };
  busy("Opening the image", 0);
  try {
    const src = await createImageBitmap(f), k = mpp / 0.5, W = Math.round(src.width * k), H = Math.round(src.height * k);
    if (W * H > 9e6) throw new Error("That is a very large area for a browser. Please crop to about 1.5 × 1.5 mm or less.");
    if (Math.min(W, H) < 128) throw new Error("That area is too small. At least 64 × 64 µm of tissue is needed.");
    const c = document.createElement("canvas");
    c.width = W; c.height = H;
    const g = c.getContext("2d", { willReadFrequently: true });
    g.imageSmoothingQuality = "high"; g.drawImage(src, 0, 0, W, H);
    worker?.terminate();
    worker = new Worker("infer.worker.mjs", { type: "module" });
    const mine = ++token;
    worker.onerror = () => mine === token && busy("The model could not start in this browser.");
    worker.onmessage = ({ data }) => {
      if (mine !== token) return;
      if (data.error) return busy("The model stopped: " + data.error);
      if (data.step) return busy(data.step, data.fraction);
      $("busy").hidden = true;
      const r = data.result;
      show({ id: "own", image: c, w: r.w, h: r.h, sources: { computer: { tissue: r.tissue, tils: r.tils, others: r.others } }, caption: `${f.name}, read at ${mpp} µm per pixel. Demonstration only: on slides from other laboratories this version was not reliable.` });
    };
    worker.postMessage({ rgba: g.getImageData(0, 0, W, H).data, W, H, settings: { ...info.settings, til_threshold: 0.1 } });
  } catch (err) { busy(err.message || "That file could not be opened as an image."); setTimeout(() => ($("busy").hidden = true), 5000); }
});

// ---------- controls ----------
for (const c of info.cases) {
  const b = document.createElement("button");
  b.type = "button"; b.dataset.id = c.id; b.textContent = c.title;
  b.addEventListener("click", () => { $("busy").hidden = true; openCase(c); });
  $("cases").append(b);
}
$("prob").value = defaults.prob;
for (const id of ["source", "margin", "prob", "foot"]) $(id).addEventListener("input", rules);
$("side").addEventListener("input", windows);
for (const id of ["mode", "showtissue", "showcells"]) $(id).addEventListener("input", render);
$("hot").addEventListener("click", () => { const b = places.reduce((a, p) => (p.v > a.v ? p : a)); $("mode").value = "window"; move(b.x, b.y); });
$("reset").addEventListener("click", () => { for (const k of ["side", "prob", "foot", "margin", "mode"]) $(k).value = defaults[k]; $("source").value = "computer"; rules(); });
const stage = $("stage");
const at = (e) => { const r = stage.getBoundingClientRect(); return [((e.clientX - r.left) / r.width) * scene.w, ((e.clientY - r.top) / r.height) * scene.h]; };
stage.addEventListener("pointerdown", (e) => {
  if (!scene || $("mode").value === "whole" || !$("busy").hidden) return;
  const [x, y] = at(e), s = side(), inside = x >= win.x && x < win.x + s && y >= win.y && y < win.y + s;
  if (!inside) move(x - s / 2, y - s / 2);
  drag = [x - win.x, y - win.y];
  stage.setPointerCapture(e.pointerId);
});
stage.addEventListener("pointermove", (e) => { if (drag) { const [x, y] = at(e); move(x - drag[0], y - drag[1]); } });
for (const t of ["pointerup", "pointercancel"]) stage.addEventListener(t, () => (drag = null));
stage.addEventListener("keydown", (e) => {
  const d = { ArrowLeft: [-25, 0], ArrowRight: [25, 0], ArrowUp: [0, -25], ArrowDown: [0, 25] }[e.key];
  if (d && $("mode").value !== "whole") { e.preventDefault(); move(win.x + d[0], win.y + d[1]); }
});

// ---------- results ----------
{
  const E = info.evaluation, pick = (s, m) => E[s].score.find((q) => q.method === m), R = info.readers;
  const names = { test: `TCGA, ${E.test.scored} patients from hospitals held out`, tiger: `TIGER, ${E.tiger.scored} slides from the Netherlands and Belgium` };
  const rows = [["", names.test, names.tiger]];
  const icc = (q) => `${q.icc.toFixed(2)} (${q.icc_ci.map((v) => v.toFixed(2)).join(" to ")})`, both = (f) => ["test", "tiger"].map(f);
  rows.push(["Agreement of network and labels (ICC: 1 is perfect, 0 is none)", ...both((s) => icc(pick(s, "network")))]);
  rows.push(["Same, for the simple color-and-shape rules", ...both((s) => icc(pick(s, "classical")))]);
  rows.push(["Same, if a person draws the stroma and the network only finds cells", ...both((s) => icc(pick(s, "human_tissue_network_cells")))]);
  rows.push(["Same, if the cells come from the labels and the network only finds stroma", ...both((s) => icc(pick(s, "network_tissue_reference_cells")))]);
  rows.push(["Same, after learning from 22 local slides (not the version on this page)", "not the question here", icc(E.adapted)]);
  rows.push(["Typical gap between network and labels", ...both((s) => `${pick(s, "network").mae.toFixed(1)} points`)]);
  rows.push(["Typical gap if you always say the middle value of that set", ...both((s) => `${pick(s, "always_this_sets_own_median").mae.toFixed(1)} points`)]);
  rows.push(["Stroma found (Dice, 1 is perfect)", ...both((s) => E[s].tissue.network.stroma.dice.toFixed(2))]);
  rows.push(["TILs found, against people's labels (F1, 1 is perfect)", ...both((s) => `${E[s].til.network.f1.toFixed(2)} on ${num(E[s].til.network.true)} cells`)]);
  $("results").innerHTML = rows.map((r, i) => `<tr>${r.map((c, j) => (i === 0 || j === 0 ? `<th scope="${i ? "row" : "col"}">${c}</th>` : `<td>${c}</td>`)).join("")}</tr>`).join("");
  $("trust").textContent = `On images like the ones it learned from, it ranks tumors well, though it reads about ${pick("test", "network").bias.toFixed(0)} points higher than the labels. On slides from two other countries it fails: agreement is close to none. Both steps go wrong there. It calls fat, glass and normal tissue "stroma", because its training images held almost none of them, and it finds the cells less well. So treat a score for your own image as a demonstration only.`;
  $("people").textContent = `In a public study, ${R.readers} readers scored ${R.regions} small regions. Two readers of the same region differed by ${R.mean_abs_difference_two_readers} points on average, and by more when the score was high. These are other slides than ours, so this shows how hard the task is. It is not a comparison with the network.`;
  const b = R.by_mean_score, W = 600, H = 34 * b.length + 24, m = 30;
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Average difference between two readers, by mean score">`;
  b.forEach((q, i) => {
    const y = 34 * i + 4, w = (q.mean_abs_difference / m) * 380;
    s += `<text x="122" y="${y + 15}" text-anchor="end">score ${q.low} to ${q.high}%</text><rect class="bar on" x="132" y="${y}" width="${w}" height="20" rx="3" data-tip="${q.regions} regions. The lowest and the highest reader were typically ${q.median_lowest_to_highest} points apart."/><text class="strong" x="${140 + w}" y="${y + 15}">${q.mean_abs_difference} points</text>`;
  });
  $("readers").innerHTML = s + `<text x="132" y="${H - 4}">average difference between two readers of the same region</text></svg>`;
  tips($("readers"));
  for (const t of ["The score is compared with labels, not with a pathologist's own TIL percentage, and not with how patients did.", "In the first set about 95% of the cell labels behind the score come from another computer model, not from people. The TILs-found row uses only cells labeled by people.", "One TIL is given 64 µm², a rule taken from a published open program. Other rules give other percentages, so do not read this number against a clinical cut-off.", "The program cannot tell stroma around invasive cancer from stroma around normal or in-situ glands. A pathologist would leave that out.", "It learned from breast cancer only."])
    $("limits").append(Object.assign(document.createElement("li"), { textContent: t }));
}
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => scene && render());
await openCase(info.cases[2]);
document.body.dataset.ready = "1";
