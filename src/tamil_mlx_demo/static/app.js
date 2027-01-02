// Tamil speech-to-text demo: records or decodes audio in the browser, resamples it to
// 16 kHz mono and sends the samples to the local server, which runs the MLX model.
// Benchmark numbers come from facts.json, written by page/build.py from the results files.
"use strict";

const RATE = 16000;
const SHORT_SECONDS = 1.5;  // below this, or when nearly silent, warn about made-up text
const QUIET_RMS = 0.004;
const $ = (id) => document.getElementById(id);
let info = null;          // /api/models
let facts = null;         // /static/facts.json
let size = "small";       // the chosen card: "small" (Fast) or "medium" (More accurate)
let recording = null;     // {ctx, stream, node, chunks, started}
let busy = false;

function gb(bytes) { return bytes ? `${(bytes / 1e9).toFixed(2)} GB` : ""; }
function say(text, isError = false) {
  const m = $("message"); m.textContent = text; m.className = isError ? "error" : "";
}
function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
}

async function api(path, options = {}) {
  const r = await fetch(path, options);
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(body.error || `HTTP ${r.status}`);
  return body;
}

// --- models ------------------------------------------------------------------------------
function modelByKey(key) { return info.models.find((m) => m.key === key); }
function keyFor(s) { return `${s}-${$("fp16").checked ? "fp16" : "8bit"}`; }
function chosenKeys() {
  const keys = [keyFor(size)];
  if ($("compare").checked && $("model-b").value !== keys[0]) keys.push($("model-b").value);
  return keys;
}

function describe(m) {
  switch (m.state) {
    case "ready": return "Ready";
    case "downloading":
      return m.bytes_total ? `Downloading… ${Math.round(100 * (m.bytes_done || 0) / m.bytes_total)}%`
                           : "Downloading…";
    case "error": return `Download failed: ${m.error}`;
    default: return m.bytes_total ? `Downloads ${gb(m.bytes_total)} once, on first use`
                                  : "Downloads once, on first use";
  }
}

function showModels() {
  if (!info || !facts) return;
  for (const s of ["small", "medium"]) {
    const m = modelByKey(keyFor(s));
    const f = facts.models[m.key];
    $(`choice-${s}`).setAttribute("aria-checked", String(s === size));
    $(`name-${s}`).textContent = m.label;
    $(`facts-${s}`).textContent =
      `${f.weights_gb.toFixed(2)} GB · ${f.median_s.toFixed(2)} s per clip · word error ${f.wer.toFixed(1)}%`;
    const st = $(`status-${s}`);
    st.textContent = describe(m);
    st.className = `choice-status ${m.state === "ready" ? "ready" : m.state === "error" ? "error" : ""}`;
    const bar = $(`bar-${s}`);
    bar.classList.toggle("on", m.state === "downloading");
    bar.firstElementChild.style.width =
      m.bytes_total ? `${100 * (m.bytes_done || 0) / m.bytes_total}%` : "5%";
  }
  const a = modelByKey(keyFor(size));
  $("snippet").textContent = a.snippet;
  $("snippet-model").textContent = a.label;
  for (const tr of $("bench").children) tr.classList.toggle("chosen", chosenKeys().includes(tr.dataset.key));
}

async function refresh() {
  info = await api("/api/models");
  showModels();
  return info;
}

async function ensureReady(key) {
  let m = modelByKey(key);
  if (m.state === "ready") return;
  await api("/api/download", { method: "POST", body: JSON.stringify({ key }) });
  for (;;) {
    await refresh();
    m = modelByKey(key);
    say(`${m.label}: ${describe(m).toLowerCase()} (only the first time)`);
    if (m.state === "ready") return;
    if (m.state === "error") throw new Error(`${m.label}: ${m.error}`);
    await new Promise((r) => setTimeout(r, 1000));
  }
}

// --- the developer panel -----------------------------------------------------------------
function gap() {
  const f = facts.models;
  return Math.max(...["small", "medium"].map((s) => Math.abs(f[`${s}-8bit`].wer - f[`${s}-fp16`].wer)));
}

function fillBench() {
  const rows = [...info.models.map((m) => [m.key, m.label]), ["turbo", "whisper-large-v3-turbo (for reference)"]];
  for (const [key, label] of rows) {
    const f = facts.models[key];
    const tr = el("tr", key === "turbo" ? "ref" : "");
    tr.dataset.key = key;
    for (const v of [label, `${f.wer.toFixed(2)}%`, `${f.cer.toFixed(2)}%`,
                     `${f.weights_gb.toFixed(2)} GB`, `${f.median_s.toFixed(2)} s`]) tr.append(el("td", "", v));
    $("bench").append(tr);
  }
  const b = facts.benchmark;
  $("bench-note").innerHTML = "";
  $("bench-note").append(
    `Error rates on ${b.name} (${b.clips.toLocaleString("en")} clips, ${b.hours} hours of everyday `
    + `speech; lower is better). Time per clip is the median over ${b.speed_clips} clips on an `
    + `${b.machine}, ${b.speed_date}. `
    + `The 8-bit versions are within ${gap().toFixed(2)} word-error points of float16. `);
  const a = el("a", "", "Compare the models on 40 recorded clips");
  a.href = facts.space; a.target = "_blank"; a.rel = "noopener";
  $("bench-note").append(a, ".");
  $("running").textContent =
    "The page records in your browser, resamples to 16 kHz mono, and sends the samples to a "
    + "server on this Mac (127.0.0.1), which runs the model with Apple's MLX through mlx-whisper. "
    + `Recordings and transcripts are saved only when you press Save, to ${info.save_dir}.`;
}

// --- audio -------------------------------------------------------------------------------
async function resample(buffer) {
  // Mix to mono and resample to 16 kHz with the browser's own resampler.
  const length = Math.max(1, Math.ceil(buffer.duration * RATE));
  const offline = new OfflineAudioContext(1, length, RATE);
  const src = offline.createBufferSource();
  src.buffer = buffer;
  src.connect(offline.destination);
  src.start();
  const out = await offline.startRendering();
  return out.getChannelData(0).slice();
}

function rms(samples) {
  let s = 0;
  for (let i = 0; i < samples.length; i++) s += samples[i] * samples[i];
  return Math.sqrt(s / Math.max(1, samples.length));
}

function setRecordUI(on) {
  $("record").classList.toggle("recording", on);
  $("record").setAttribute("aria-label", on ? "Stop recording" : "Start recording");
  $("record-label").textContent = on ? "Listening… press again to stop" : "Press to record, then speak Tamil";
  if (!on) { $("record").style.setProperty("--level", 0); $("timer").textContent = ""; }
}

async function startRecording() {
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false,
             autoGainControl: false },
  });
  const ctx = new AudioContext();
  await ctx.audioWorklet.addModule("/static/recorder-worklet.js");
  const source = ctx.createMediaStreamSource(stream);
  const node = new AudioWorkletNode(ctx, "recorder");
  const mute = ctx.createGain();
  mute.gain.value = 0;
  source.connect(node).connect(mute).connect(ctx.destination);
  const chunks = [];
  node.port.onmessage = (e) => {
    chunks.push(e.data);
    $("record").style.setProperty("--level", Math.min(1, rms(e.data) * 12).toFixed(2));
  };
  recording = { ctx, stream, node, chunks, started: performance.now() };
  setRecordUI(true);
  say("");
  tick();
}

function clock(s) { return `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`; }

function tick() {
  if (!recording) return;
  const s = (performance.now() - recording.started) / 1000;
  const t = info.tested_seconds;
  $("timer").textContent = s <= t ? `${clock(s)} / ${clock(t)}`
                                  : `${clock(s)} · longer than the ${t} s the models were tested on`;
  if (s >= t) { stopRecording(); return; }  // stop at the tested length
  setTimeout(tick, 200);
}

async function stopRecording() {
  if (!recording) return;
  const { ctx, stream, chunks } = recording;
  recording = null;
  stream.getTracks().forEach((t) => t.stop());
  setRecordUI(false);
  const n = chunks.reduce((a, c) => a + c.length, 0);
  const buffer = ctx.createBuffer(1, Math.max(1, n), ctx.sampleRate);
  const data = buffer.getChannelData(0);
  let at = 0;
  for (const c of chunks) { data.set(c, at); at += c.length; }
  await ctx.close();
  await useAudio(await resample(buffer), { title: "Your recording" });
}

async function decode(bytes) {
  const ctx = new AudioContext();
  try { return await resample(await ctx.decodeAudioData(bytes)); } finally { ctx.close(); }
}

async function useFile(file) {
  say(`Reading ${file.name}…`);
  try {
    await useAudio(await decode(await file.arrayBuffer()), { title: file.name });
  } catch (e) {
    say(`This browser can't read ${file.name} (${e.message || e}). Try WAV or MP3.`, true);
  }
}

async function useSample() {
  say("Loading the sample…");
  try {
    const r = await fetch(`/static/${facts.sample.file}`);
    await useAudio(await decode(await r.arrayBuffer()),
                   { title: "Sample clip from FLEURS", reference: facts.sample.reference });
  } catch (e) { say(`Couldn't load the sample: ${e.message || e}`, true); }
}

function wavBlob(samples) {
  const buf = new ArrayBuffer(44 + samples.length * 2);
  const v = new DataView(buf);
  const str = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  str(0, "RIFF"); v.setUint32(4, 36 + samples.length * 2, true); str(8, "WAVEfmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, RATE, true); v.setUint32(28, RATE * 2, true); v.setUint16(32, 2, true);
  v.setUint16(34, 16, true); str(36, "data"); v.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) {
    const x = Math.max(-1, Math.min(1, samples[i]));
    v.setInt16(44 + i * 2, x < 0 ? x * 0x8000 : x * 0x7fff, true);
  }
  return new Blob([buf], { type: "audio/wav" });
}

// --- results -----------------------------------------------------------------------------
function lcsKeep(a, b) {
  // Which words of a and b are in their longest common subsequence.
  const dp = Array.from({ length: a.length + 1 }, () => new Array(b.length + 1).fill(0));
  for (let i = a.length - 1; i >= 0; i--) for (let j = b.length - 1; j >= 0; j--)
    dp[i][j] = a[i] === b[j] ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]);
  const ka = new Array(a.length).fill(false), kb = new Array(b.length).fill(false);
  let i = 0, j = 0;
  while (i < a.length && j < b.length) {
    if (a[i] === b[j]) { ka[i++] = true; kb[j++] = true; }
    else if (dp[i + 1][j] >= dp[i][j + 1]) i++; else j++;
  }
  return [ka, kb];
}

function fillText(p, words, keep) {
  p.textContent = "";
  words.forEach((w, i) => {
    if (i) p.append(" ");
    if (keep && !keep[i]) p.append(el("span", "diff", w)); else p.append(w);
  });
}

function speedText(rtf) {
  if (!rtf) return "";
  const x = 1 / rtf;
  return `${x >= 10 ? Math.round(x) : x.toFixed(1)}× faster than real time`;
}

function outputCard(m, r) {
  const box = el("div", "output");
  box.append(el("div", "model-chip", m.label));
  const text = el("p", "text", r.text || "(no speech recognised)");
  text.lang = "ta";
  const stats = el("div", "stats");
  stats.append(el("span", "speed", speedText(r.rtf)),
               el("span", "", `${r.seconds.toFixed(2)} s for ${r.audio_seconds.toFixed(1)} s of audio`),
               el("span", "", r.rtf != null ? `real-time factor ${r.rtf.toFixed(3)}` : ""),
               el("span", "", gb(m.bytes_total)));
  const copy = el("button", "button small-button", "Copy text");
  copy.type = "button";
  copy.onclick = () => navigator.clipboard.writeText(r.text).then(() => { copy.textContent = "Copied"; });
  box.append(text, stats, copy);
  return { box, text };
}

function toBase64(floats) {
  const bytes = new Uint8Array(floats.buffer);
  let s = "";
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(s);
}

async function useAudio(samples, source) {
  if (busy) return;
  const seconds = samples.length / RATE;
  if (seconds < 0.1) { say("That recording is empty.", true); return; }
  if (seconds > info.max_seconds) {
    say(`Audio longer than ${info.max_seconds / 60} minutes isn't accepted.`, true); return;
  }
  busy = true;
  $("record").classList.add("busy");
  const entry = el("article", "entry");
  const head = el("div", "entry-head");
  const player = document.createElement("audio");
  player.controls = true;
  player.src = URL.createObjectURL(wavBlob(samples));
  head.append(el("strong", "", source.title), el("span", "small", `${seconds.toFixed(1)} s`), player);
  const outputs = el("div", "outputs");
  entry.append(head, outputs);
  const results = [], texts = [];
  try {
    for (const key of chosenKeys()) {
      await ensureReady(key);
      const m = modelByKey(key);
      say(`Transcribing with ${m.label}…`);
      if (!entry.isConnected) $("results").prepend(entry);
      const r = await api(`/api/transcribe?model=${encodeURIComponent(key)}`, {
        method: "POST", headers: { "Content-Type": "application/octet-stream" },
        body: samples.buffer.slice(0),
      });
      results.push(r);
      const card = outputCard(m, r);
      texts.push(card.text);
      outputs.append(card.box);
    }
    if (results.length === 2) {  // mark the words where the two models differ
      outputs.classList.add("two");
      const [wa, wb] = results.map((r) => r.text.split(/\s+/).filter(Boolean));
      const bare = (w) => w.normalize("NFC").replace(/[\u200b-\u200d\p{P}]/gu, "");
      const [ka, kb] = lcsKeep(wa.map(bare), wb.map(bare));
      fillText(texts[0], wa, ka); fillText(texts[1], wb, kb);
      entry.append(el("p", "small", "Highlighted: words where the two models differ."));
    }
    if (seconds < SHORT_SECONDS || rms(samples) < QUIET_RMS) {
      entry.append(el("p", "warn", "This clip is very short or quiet. On silence the models can "
        + "write a sentence nobody said, often in the style of a news bulletin."));
    } else if (seconds > info.tested_seconds) {
      entry.append(el("p", "warn", `Longer than the ${info.tested_seconds} s the models were tested on: `
        + "it works, but accuracy there wasn't measured."));
    }
    if (source.reference) {
      const ref = el("p", "reference", "What was actually said (the FLEURS reference):");
      const span = el("span", "", source.reference);
      span.lang = "ta";
      ref.append(span);
      entry.append(ref);
    }
    const foot = el("div", "entry-foot");
    const save = el("button", "button small-button", "Save recording and transcript");
    save.type = "button";
    const saved = el("span");
    save.onclick = async () => {
      try {
        const r = await api("/api/save", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ audio: toBase64(samples), transcripts: results }),
        });
        saved.textContent = `Saved to ${r.wav}`;
      } catch (e) { say(e.message, true); }
    };
    foot.append(save, saved);
    entry.append(foot);
    say("");
  } catch (e) {
    say(e.message, true);
    if (!results.length) entry.remove();
  } finally {
    busy = false;
    $("record").classList.remove("busy");
  }
}

// --- wiring ------------------------------------------------------------------------------
function micHelp(e) {
  if (e.name === "NotAllowedError") {
    return "Microphone access is blocked. In Safari: Safari menu → Settings for This Website → "
      + "Microphone → Allow. In Chrome: click the icon left of the address → Microphone → Allow. "
      + "If it's still blocked, allow your browser in System Settings → Privacy & Security → Microphone.";
  }
  return `Microphone: ${e.message || e}`;
}

async function toggleRecording() {
  if (busy && !recording) return;
  try { recording ? await stopRecording() : await startRecording(); }
  catch (e) { recording = null; setRecordUI(false); say(micHelp(e), true); }
}

async function init() {
  try {
    [facts] = await Promise.all([api("/static/facts.json"), refresh()]);
  } catch (e) { say(`Can't reach the demo server: ${e.message}`, true); return; }
  size = modelByKey(info.default)?.size || "small";
  const b = $("model-b");
  for (const m of info.models) { const o = el("option", "", m.label); o.value = m.key; b.append(o); }
  b.value = "medium-8bit";
  fillBench();
  showModels();

  for (const s of ["small", "medium"]) $(`choice-${s}`).onclick = () => { size = s; showModels(); };
  $("fp16").onchange = showModels;
  $("compare").onchange = showModels;
  b.onchange = showModels;
  $("record").onclick = toggleRecording;
  $("sample").onclick = useSample;
  $("file").onchange = (e) => { if (e.target.files[0]) useFile(e.target.files[0]); e.target.value = ""; };
  $("copy-snippet").onclick = () => navigator.clipboard.writeText($("snippet").textContent)
    .then(() => { $("copy-snippet").textContent = "Copied"; });

  document.addEventListener("keydown", (e) => {
    if (e.code !== "Space" || e.repeat) return;
    const t = e.target.tagName;
    if (["INPUT", "SELECT", "TEXTAREA", "BUTTON", "SUMMARY", "AUDIO", "A"].includes(t)) return;
    e.preventDefault();
    toggleRecording();
  });
  let depth = 0;
  document.addEventListener("dragenter", (e) => { e.preventDefault(); depth++; document.body.classList.add("dragging"); });
  document.addEventListener("dragleave", () => { if (--depth <= 0) { depth = 0; document.body.classList.remove("dragging"); } });
  document.addEventListener("dragover", (e) => e.preventDefault());
  document.addEventListener("drop", (e) => {
    e.preventDefault(); depth = 0; document.body.classList.remove("dragging");
    if (e.dataTransfer.files[0]) useFile(e.dataTransfer.files[0]);
  });
}

init();
