// Tamil speech-to-text demo: records or decodes audio in the browser, resamples it to
// 16 kHz mono and sends the samples to the local server, which runs the MLX model.
"use strict";

const RATE = 16000;
const $ = (id) => document.getElementById(id);
let info = null;          // /api/models
let audio16k = null;      // Float32Array of the last audio
let lastResults = [];
let recording = null;     // {ctx, stream, node, chunks, started}

function gb(bytes) { return bytes ? `${(bytes / 1e9).toFixed(2)} GB` : ""; }
function say(text, isError = false) {
  const m = $("message"); m.textContent = text; m.className = isError ? "error" : "";
}

async function api(path, options = {}) {
  const r = await fetch(path, options);
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(body.error || `HTTP ${r.status}`);
  return body;
}

// --- models ------------------------------------------------------------------------------
function modelByKey(key) { return info.models.find((m) => m.key === key); }

function describe(m) {
  switch (m.state) {
    case "ready": return "ready";
    case "downloading":
      return m.bytes_total ? `downloading… ${Math.round(100 * (m.bytes_done || 0) / m.bytes_total)}%`
                           : "downloading…";
    case "error": return `download failed: ${m.error}`;
    default: return m.bytes_total ? `downloads ${gb(m.bytes_total)} on first use`
                                  : "downloads on first use";
  }
}

function fillSelect(select, chosen) {
  select.innerHTML = "";
  for (const m of info.models) {
    const o = document.createElement("option");
    o.value = m.key;
    o.textContent = `${m.label}${m.bytes_total ? ` (${gb(m.bytes_total)})` : ""}`;
    select.appendChild(o);
  }
  select.value = chosen;
}

function showStatus() {
  if (!modelByKey($("model-a").value)) return;  // selects not filled yet
  $("status-a").textContent = describe(modelByKey($("model-a").value));
  $("status-b").textContent = describe(modelByKey($("model-b").value));
  $("snippet").textContent = modelByKey($("model-a").value).snippet;
}

async function refresh() {
  info = await api("/api/models");
  showStatus();
  return info;
}

async function ensureReady(key) {
  let m = modelByKey(key);
  if (m.state === "ready") return;
  await api("/api/download", { method: "POST", body: JSON.stringify({ key }) });
  for (;;) {
    await refresh();
    m = modelByKey(key);
    say(`${m.label}: ${describe(m)}`);
    if (m.state === "ready") return;
    if (m.state === "error") throw new Error(`${m.label}: ${m.error}`);
    await new Promise((r) => setTimeout(r, 1000));
  }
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
  node.port.onmessage = (e) => chunks.push(e.data);
  recording = { ctx, stream, node, chunks, started: performance.now() };
  $("record").textContent = "■ Stop";
  $("record").classList.add("recording");
  tick();
}

function tick() {
  if (!recording) { $("timer").textContent = ""; return; }
  const s = (performance.now() - recording.started) / 1000;
  $("timer").textContent = `${s.toFixed(0)} s${s > info.tested_seconds ? " (longer than tested)" : ""}`;
  if (s >= info.max_seconds) { stopRecording(); return; }
  setTimeout(tick, 250);
}

async function stopRecording() {
  const { ctx, stream, chunks } = recording;
  recording = null;
  stream.getTracks().forEach((t) => t.stop());
  $("record").textContent = "● Record";
  $("record").classList.remove("recording");
  const n = chunks.reduce((a, c) => a + c.length, 0);
  const buffer = ctx.createBuffer(1, Math.max(1, n), ctx.sampleRate);
  const data = buffer.getChannelData(0);
  let at = 0;
  for (const c of chunks) { data.set(c, at); at += c.length; }
  await ctx.close();
  await useAudio(await resample(buffer));
}

async function useFile(file) {
  say(`Reading ${file.name}…`);
  const ctx = new AudioContext();
  try {
    const buffer = await ctx.decodeAudioData(await file.arrayBuffer());
    await useAudio(await resample(buffer));
  } catch (e) {
    say(`This browser can't read ${file.name} (${e.message || e}). Try WAV or MP3.`, true);
  } finally {
    ctx.close();
  }
}

// --- transcription -----------------------------------------------------------------------
function resultCard(m, r) {
  const card = document.createElement("article");
  card.className = "result";
  const h = document.createElement("h3");
  h.textContent = m.label;
  const text = document.createElement("p");
  text.className = "text";
  text.lang = "ta";
  text.textContent = r.text || "(no speech recognised)";
  const meta = document.createElement("p");
  meta.className = "meta";
  meta.textContent = `${r.seconds.toFixed(2)} s for ${r.audio_seconds.toFixed(1)} s of audio` +
    (r.rtf != null ? ` · real-time factor ${r.rtf.toFixed(3)}` : "") +
    (r.untested_length ? " · longer than the 30 s the models were tested on" : "");
  const copy = document.createElement("button");
  copy.type = "button";
  copy.textContent = "Copy";
  copy.onclick = () => navigator.clipboard.writeText(r.text).then(() => { copy.textContent = "Copied"; });
  card.append(h, text, meta, copy);
  return card;
}

async function useAudio(samples) {
  const seconds = samples.length / RATE;
  if (seconds < 0.1) { say("That recording is empty.", true); return; }
  if (seconds > info.max_seconds) {
    say(`Audio longer than ${info.max_seconds / 60} minutes isn't accepted.`, true); return;
  }
  audio16k = samples;
  lastResults = [];
  $("results").innerHTML = "";
  $("after").hidden = true;
  $("saved").textContent = "";
  const keys = [$("model-a").value];
  if ($("compare").checked && $("model-b").value !== keys[0]) keys.push($("model-b").value);
  try {
    for (const key of keys) {
      await ensureReady(key);
      const m = modelByKey(key);
      say(`Transcribing with ${m.label}…`);
      const r = await api(`/api/transcribe?model=${encodeURIComponent(key)}`, {
        method: "POST", headers: { "Content-Type": "application/octet-stream" },
        body: samples.buffer.slice(0),
      });
      lastResults.push(r);
      $("results").appendChild(resultCard(m, r));
    }
    say("");
    $("after").hidden = false;
  } catch (e) {
    say(e.message, true);
  }
}

function toBase64(floats) {
  const bytes = new Uint8Array(floats.buffer);
  let s = "";
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(s);
}

async function saveAll() {
  try {
    const r = await api("/api/save", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ audio: toBase64(audio16k), transcripts: lastResults }),
    });
    $("saved").textContent = `Saved to ${r.wav} and ${r.txt}`;
  } catch (e) { say(e.message, true); }
}

// --- wiring ------------------------------------------------------------------------------
async function init() {
  try { await refresh(); } catch (e) { say(`Can't reach the demo server: ${e.message}`, true); return; }
  fillSelect($("model-a"), info.default);
  fillSelect($("model-b"), info.models.find((m) => m.key !== info.default && m.size === "medium")?.key || info.default);
  showStatus();
  $("model-a").onchange = showStatus;
  $("model-b").onchange = showStatus;
  $("compare").onchange = () => { $("row-b").hidden = !$("compare").checked; };
  $("record").onclick = async () => {
    try { recording ? await stopRecording() : await startRecording(); }
    catch (e) { say(`Microphone: ${e.message}. Allow microphone access for this page and try again.`, true); }
  };
  $("file").onchange = (e) => e.target.files[0] && useFile(e.target.files[0]);
  const drop = $("drop");
  drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
  drop.ondragleave = () => drop.classList.remove("over");
  drop.ondrop = (e) => {
    e.preventDefault(); drop.classList.remove("over");
    if (e.dataTransfer.files[0]) useFile(e.dataTransfer.files[0]);
  };
  $("save").onclick = saveAll;
}

init();
