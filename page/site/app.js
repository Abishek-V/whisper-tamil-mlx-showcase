// Renders the comparison page from data.js (built from the results files).
"use strict";

const D = window.PAGE_DATA;
const $ = (id) => document.getElementById(id);
const el = (tag, attrs = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v; else if (k === "text") e.textContent = v; else e.setAttribute(k, v);
  }
  for (const k of kids) e.append(k);
  return e;
};
const f2 = (x) => (x == null ? "—" : x.toFixed(2));
const shown = new Set(D.models.map((m) => m.key));

function fillNumbers() {
  const values = {
    benchmark_clips: D.benchmark_clips.toLocaleString("en"), benchmark_hours: D.benchmark_hours.toFixed(1),
    speed_clips: D.speed_clips, speed_date: D.speed_date, gate_points: D.gate_points,
    n_clips: D.clips.length, clips_with_digits: D.clips_with_digits, clips_with_latin: D.clips_with_latin,
    fleurs_total: D.fleurs_total, fleurs_revision_short: D.fleurs_revision.slice(0, 7),
    machine: D.session.machine, memory_gb: D.session.memory_gb, macos: D.session.macos,
    mlx: D.session.mlx, mlx_whisper: D.session.mlx_whisper, seed: D.rule.seed,
    max_clip: D.rule.max_clip_seconds, sel_counts: `${D.rule.counts[0]}, ${D.rule.counts[1]} and ${D.rule.counts[2]}`,
    tokens_base: D.rule.tokens_base, tps: D.rule.tokens_per_second, max_sample_len: D.rule.max_sample_len,
  };
  for (const node of document.querySelectorAll("[data-k]")) node.textContent = values[node.dataset.k];
  const links = { github: D.github, tool: `${D.tool.repo}/tree/${D.tool.commit}` };
  for (const a of document.querySelectorAll("[data-href]")) a.href = links[a.dataset.href];
  $("shas").textContent = D.models.map((m) => `${m.label} ${D.weights_sha256[m.key]}`).join("; ");
}

function benchTable() {
  const t = $("bench");
  t.append(el("thead", {}, el("tr", {}, ...["Model", "WER", "CER", "Loops", "Real-time factor", "Size"]
    .map((h) => el("th", { scope: "col", text: h })))));
  const body = el("tbody");
  for (const r of D.benchmark) {
    const name = r.repo
      ? el("a", { href: `https://huggingface.co/${r.repo}`, target: "_blank", rel: "noopener", text: r.label })
      : el("span", { text: `${r.label} (not released)` });
    body.append(el("tr", { class: r.released ? "" : "muted" }, el("th", { scope: "row" }, name),
      el("td", { text: f2(r.wer) }), el("td", { text: f2(r.cer) }), el("td", { text: String(r.loops) }),
      el("td", { text: r.rtf == null ? "—" : r.rtf.toFixed(3) }), el("td", { text: `${r.weights_gb.toFixed(2)} GB` })));
  }
  t.append(body);
}

function onClipsTable() {
  const t = $("onclips");
  t.append(el("caption", { text: `On these ${D.clips.length} clips only` }));
  t.append(el("thead", {}, el("tr", {}, ...["Model", "WER", "CER"].map((h) => el("th", { scope: "col", text: h })))));
  const body = el("tbody");
  for (const m of D.models) {
    const r = D.on_clips[m.key];
    body.append(el("tr", {}, el("th", { scope: "row", text: m.label }), el("td", { text: f2(r.wer) }),
      el("td", { text: f2(r.cer) })));
  }
  t.append(body);
}

function toggles() {
  const box = $("model-toggles");
  for (const m of D.models) {
    const cb = el("input", { type: "checkbox", id: `t-${m.key}` });
    cb.checked = true;
    cb.onchange = () => { cb.checked ? shown.add(m.key) : shown.delete(m.key); render(); };
    box.append(el("label", {}, cb, ` ${m.label}`));
  }
}

function words(out) {
  const p = el("p", { class: "text", lang: "ta" });
  if (!out.words.length) { p.append(el("span", { class: "empty", text: "(nothing written)" })); return p; }
  for (const w of out.words) {
    const attrs = { class: `w ${w.op}` };
    if (w.op === "sub") { attrs.title = `reference: ${w.ref}`; attrs["data-ref"] = w.ref; attrs.tabindex = "0"; }
    if (w.op === "del") attrs.title = "missing from the output";
    p.append(el("span", attrs, w.w), " ");
  }
  return p;
}

function spread(c, keys) {
  const e = keys.map((k) => c.outputs[k].errors);
  return Math.max(...e) - Math.min(...e);
}

function render() {
  const keys = D.models.map((m) => m.key).filter((k) => shown.has(k));
  const view = $("view").value;
  $("legend").hidden = view !== "marked";
  let list = D.clips.map((c, i) => ({ c, i }));
  if ($("disagree").checked) {
    list = list.filter(({ c }) => new Set(keys.map((k) => c.outputs[k].words
      .filter((w) => w.op !== "del").map((w) => w.w).join(" "))).size > 1);
  }
  const order = $("order").value;
  const total = (c) => keys.reduce((a, k) => a + c.outputs[k].errors, 0);
  if (order === "errors") list.sort((a, b) => total(b.c) - total(a.c) || a.i - b.i);
  else if (order === "spread") list.sort((a, b) => spread(b.c, keys) - spread(a.c, keys) || a.i - b.i);
  $("count").textContent = `${list.length} of ${D.clips.length} clips shown`;
  const root = $("clips");
  root.replaceChildren();
  for (const { c, i } of list) {
    const art = el("article", { class: "clip" });
    art.append(el("header", {}, el("h3", { text: `Clip ${i + 1}` }),
      el("span", { class: "meta", text: `${c.duration.toFixed(1)} s · ${c.ref_words} words` })));
    art.append(el("audio", { controls: "", preload: "none", src: `audio/${c.file}` }));
    art.append(el("div", { class: "row ref" }, el("span", { class: "who", text: "Reference" }),
      el("p", { class: "text", lang: "ta", text: c.reference })));
    for (const k of keys) {
      const m = D.models.find((x) => x.key === k);
      const out = c.outputs[k];
      const body = view === "marked" ? words(out) : el("p", { class: "text", lang: "ta", text: out.text || "(nothing written)" });
      art.append(el("div", { class: "row" },
        el("span", { class: "who" }, m.label, el("small", { text: ` ${out.errors} word error${out.errors === 1 ? "" : "s"}` })), body));
    }
    root.append(art);
  }
}

function chart() {
  const rows = D.benchmark.filter((r) => r.median_s != null);
  const W = 640, H = 330, L = 56, R = 20, T = 16, B = 46;
  const xmax = Math.max(...rows.map((r) => r.median_s)) * 1.12;
  const ys = rows.map((r) => r.wer), ymin = Math.floor((Math.min(...ys) - 4) / 10) * 10;
  const ymax = Math.ceil((Math.max(...ys) + 4) / 10) * 10;
  const x = (v) => L + (v / xmax) * (W - L - R), y = (v) => T + (1 - (v - ymin) / (ymax - ymin)) * (H - T - B);
  const rad = (gb) => 14 * Math.sqrt(gb);  // area proportional to file size
  const NS = "http://www.w3.org/2000/svg";
  const s = (tag, attrs, text) => {
    const e = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    if (text != null) e.textContent = text;
    return e;
  };
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart" });
  for (let v = ymin; v <= ymax; v += 10) {
    svg.append(s("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), class: "grid" }));
    svg.append(s("text", { x: L - 8, y: y(v) + 4, class: "tick", "text-anchor": "end" }, String(v)));
  }
  const step = xmax > 1.5 ? 0.5 : 0.25;
  for (let v = 0; v <= xmax; v += step) {
    svg.append(s("text", { x: x(v), y: H - B + 18, class: "tick", "text-anchor": "middle" }, `${v} s`));
  }
  svg.append(s("text", { x: (L + W - R) / 2, y: H - 6, class: "axis", "text-anchor": "middle" }, "Time per clip (median)"));
  svg.append(s("text", { x: 14, y: (T + H - B) / 2, class: "axis", "text-anchor": "middle",
    transform: `rotate(-90 14 ${(T + H - B) / 2})` }, "Word errors per 100 words"));
  const tip = el("p", { class: "tip", "aria-live": "polite" });
  const show = (r) => { tip.textContent = `${r.label}${r.released ? "" : " (not released)"}: ${r.wer.toFixed(2)} word errors per 100 words, ${r.median_s.toFixed(2)} s per clip, ${r.weights_gb.toFixed(2)} GB`; };
  for (const r of [...rows].sort((a, b) => b.weights_gb - a.weights_gb)) {
    const kind = !r.released ? "dot off" : r.repo && r.repo.startsWith("abysss2/") ? "dot ours" : "dot other";
    const g = s("g", { tabindex: "0", class: kind });
    g.append(s("circle", { cx: x(r.median_s), cy: y(r.wer), r: rad(r.weights_gb) }));
    g.append(s("title", {}, r.label));
    const cx = x(r.median_s), cy = y(r.wer), rr = rad(r.weights_gb);
    const pos = r.label.includes("4-bit") ? [cx - rr - 4, cy + rr + 12, "end"]
      : r.label.includes("8-bit") ? [cx, cy - rr - 6, "middle"]
      : r.label.includes("float16") ? [cx, cy + rr + 15, "middle"]
      : [cx + rr + 5, cy + 4, "start"];
    g.append(s("text", { x: pos[0], y: pos[1], class: "lbl", "text-anchor": pos[2] },
      r.label.replace("Tamil ", "")));
    g.onmouseenter = g.onfocus = g.onclick = () => show(r);
    svg.append(g);
  }
  $("chart").append(svg, tip);
  show(rows[0]);
}

fillNumbers();
chart();
benchTable();
onClipsTable();
toggles();
for (const id of ["disagree", "order", "view"]) $(id).onchange = render;
render();
