import "./style.css";
import { classify } from "./classifier.js";
import { copy } from "./copy.js";
import { extract, spectrogram, SAMPLE_RATE } from "./features.js";
import { drawFeatures, drawSpectrogram, drawStripes, drawThumb, envelope } from "./draw.js";
import { renderFlow } from "./flow.tsx";
import { headingMarkup } from "./heading.js";

const $ = (id) => document.getElementById(id);
const calm = matchMedia("(prefers-reduced-motion: reduce)");
const MAX_SECONDS = 6;
const BREEDS = { MC: "Maine Coon", EU: "European Shorthair" };
const CLIP_SECONDS = 2; // typical clip length in the dataset

const original = new Map(); // English text as written in index.html
const state = { lang: "en", tone: "sweet", result: null, clip: null, model: null, metrics: null, run: 0, status: "privacy", examples: [] };
const t = () => copy[state.lang];

// ---------- audio ----------

let audioContext;
function player() {
  audioContext ??= new AudioContext();
  audioContext.resume();
  return audioContext;
}

/** Decode any audio file the browser understands to mono 8 kHz samples. */
async function decode(bytes) {
  const buffer = await new OfflineAudioContext(1, 1, SAMPLE_RATE).decodeAudioData(bytes);
  const mono = new Float32Array(buffer.length);
  for (let c = 0; c < buffer.numberOfChannels; c++) {
    buffer.getChannelData(c).forEach((v, i) => { mono[i] += v / buffer.numberOfChannels; });
  }
  return mono;
}

/** The loudest two seconds of a longer recording, to match the training clips. */
function loudestPart(samples) {
  const size = CLIP_SECONDS * SAMPLE_RATE;
  if (samples.length <= size * 1.5) return samples;
  let energy = 0, best = 0, start = 0;
  for (let i = 0; i < samples.length; i++) {
    energy += samples[i] ** 2;
    if (i >= size) energy -= samples[i - size] ** 2;
    if (i >= size - 1 && energy > best) { best = energy; start = i - size + 1; }
  }
  return samples.slice(start, start + size);
}

function play(samples) {
  const context = player();
  const buffer = context.createBuffer(1, samples.length, SAMPLE_RATE);
  buffer.copyToChannel(Float32Array.from(samples), 0);
  const source = context.createBufferSource();
  source.buffer = buffer;
  source.connect(context.destination);
  source.start();
  return source;
}

// ---------- the cat ----------

const stripes = $("stripes");
function pose(levels, progress, level) {
  drawStripes(stripes, levels, progress);
  $("mouth").setAttribute("ry", (level * 17).toFixed(1));
}
function rest() {
  $("cat").removeAttribute("data-busy");
  pose(state.result?.levels ?? null, 1, 0);
}

// ---------- results ----------

/** Spell the meow from the sound: longer meows get more o's. */
function spell(seconds) {
  return `M${"e".repeat(1 + Math.round(seconds))}${"o".repeat(Math.max(2, Math.round(seconds * 7)))}ng`;
}

function analyse(samples, truth) {
  const { label, scores } = classify(samples, state.model);
  const features = extract(samples, state.model);
  return {
    samples, truth, label, scores,
    levels: envelope(samples, 120),
    z: features.map((v, i) => (v - state.model.mean[i]) / state.model.scale[i]),
    raw: spell(features[features.length - 2]),
  };
}

function verdict({ label, scores, truth }) {
  const ranked = Object.values(scores).sort((a, b) => b - a);
  let text = t().guess(t().contexts[label], Math.round(ranked[0] * 100));
  if (ranked[0] - ranked[1] < 0.15) text += t().unsure;
  if (!truth) return text + t().newCat;
  return text + (truth === label ? t().right : t().wrong)(t().contexts[truth]);
}

function renderScores() {
  const scores = state.result?.scores ?? {};
  $("scores").replaceChildren(...["B", "F", "I"].map((c) => {
    const row = document.createElement("div");
    row.className = "score";
    if (state.result?.label === c) row.dataset.top = "";
    const name = document.createElement("span"), bar = document.createElement("div"), fill = document.createElement("i"), value = document.createElement("b");
    name.textContent = t().contexts[c];
    bar.className = "bar";
    fill.style.width = `${(scores[c] ?? 0) * 100}%`;
    value.textContent = `${Math.round((scores[c] ?? 0) * 100)}%`;
    bar.append(fill);
    row.append(name, bar, value);
    return row;
  }));
}

function renderDetails() {
  renderScores();
  if (!state.result) return;
  drawSpectrogram($("spectrogram"), spectrogram(state.result.samples));
  drawFeatures($("features"), state.result.z);
}

function renderMessage() {
  if (!state.result) return;
  const message = t().messages[state.tone][state.result.label];
  $("raw").textContent = state.result.raw;
  $("clean").textContent = message;
  $("word").textContent = message;
  $("verdict").textContent = verdict(state.result);
}

/** The moving text holds real model output: the latest meow first, then the examples. */
function renderStream() {
  const results = [state.result, ...state.examples].filter(Boolean);
  const raw = results.map((r, i) => `${r.raw.toLowerCase()}${["…", ", mrrp,", "… prrrt"][i % 3]}`).join(" ");
  const messages = results.map((r) => t().messages[state.tone][r.label]);
  renderFlow(raw, messages.filter((m, i) => m !== messages[i - 1]).join(" "));
}

const pause = (ms) => new Promise((done) => setTimeout(done, ms));

/** Play a recording: stripes follow the sound, then the message appears. */
async function present(result, { sound }) {
  const run = ++state.run;
  state.source?.stop();
  state.source = null;
  state.result = result;
  for (const id of ["raw", "clean", "verdict", "word"]) $(id).textContent = "";
  delete $("word").dataset.struck;
  $("cat").dataset.busy = "";

  const duration = (result.samples.length / SAMPLE_RATE) * 1000;
  if (sound) state.source = play(result.samples);
  if (!calm.matches || sound) {
    const began = performance.now();
    await new Promise((done) => {
      // Timer as a fallback: animation frames stop in a background tab.
      const end = setTimeout(done, duration + 50);
      (function frame() {
        const progress = Math.min(1, (performance.now() - began) / duration);
        if (run !== state.run || progress >= 1) { clearTimeout(end); return done(); }
        const index = Math.floor(progress * result.levels.length);
        if (!calm.matches) pose(result.levels, progress, result.levels[index]);
        $("raw").textContent = $("word").textContent = result.raw.slice(0, Math.ceil(progress * result.raw.length));
        requestAnimationFrame(frame);
      })();
    });
    if (run !== state.run) return;
    $("raw").textContent = $("word").textContent = result.raw;
    $("word").dataset.struck = "";
    await pause(650);
    if (run !== state.run) return;
    delete $("word").dataset.struck;
  }
  rest();
  renderMessage();
  renderDetails();
  renderStream();
}

function setStatus(key) {
  state.status = key;
  $("status").textContent = t()[key] ?? t().errors[key];
}

async function useBytes(bytes) {
  let samples;
  setStatus("reading");
  try {
    samples = loudestPart(await decode(bytes));
  } catch {
    return setStatus("decode");
  }
  try {
    const result = analyse(samples, null);
    selectClip(null);
    setStatus("privacy");
    await present(result, { sound: false });
  } catch (error) {
    setStatus(error.code ?? "decode");
  }
}

// ---------- recording: hold, or tap once to start and again to stop ----------

const hold = $("hold");
let recording = null;

function setHold(on) {
  hold.toggleAttribute("data-on", on);
  hold.firstElementChild.textContent = on ? t().release : t().hold;
}

async function startRecording() {
  const session = { pressedAt: performance.now() };
  recording = session;
  state.run++; // cancels any playback still on screen
  state.source?.stop();
  state.source = null;
  setHold(true);
  let stream;
  try {
    // Speech clean-up filters treat meows as noise, so turn them off.
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    });
  } catch (error) {
    recording = null;
    setHold(false);
    rest();
    return setStatus(error.name === "NotAllowedError" ? "denied" : "mic");
  }
  setStatus("listening");
  $("cat").dataset.busy = "";

  const recorder = new MediaRecorder(stream);
  const chunks = [];
  recorder.ondataavailable = (event) => chunks.push(event.data);
  recorder.onstop = async () => {
    stream.getTracks().forEach((track) => track.stop());
    clearTimeout(session.limit);
    recording = null;
    setHold(false);
    rest();
    await useBytes(await new Blob(chunks, { type: recorder.mimeType }).arrayBuffer());
  };
  recorder.start();
  session.recorder = recorder;
  session.limit = setTimeout(stopRecording, MAX_SECONDS * 1000);

  const context = player(), analyser = context.createAnalyser(), wave = new Float32Array(1024), levels = new Array(120).fill(0);
  analyser.fftSize = 1024;
  context.createMediaStreamSource(stream).connect(analyser);
  (function frame() {
    if (recorder.state !== "recording") return;
    analyser.getFloatTimeDomainData(wave);
    const level = Math.min(1, Math.sqrt(wave.reduce((a, v) => a + v * v, 0) / wave.length) * 6);
    levels.push(level);
    levels.shift();
    pose(levels, 1, level);
    requestAnimationFrame(frame);
  })();
}

function stopRecording() {
  if (recording?.recorder?.state === "recording") recording.recorder.stop();
}
function press() {
  if (!state.model) return;
  if (recording) stopRecording();
  else startRecording();
}
function letGo() {
  // A quick tap, or a release while the permission prompt is open, keeps recording.
  if (recording?.recorder && performance.now() - recording.pressedAt > 400) stopRecording();
}
hold.addEventListener("pointerdown", (event) => { if (event.button === 0) press(); });
addEventListener("pointerup", letGo);
hold.addEventListener("contextmenu", (event) => event.preventDefault());
const isPressKey = (event) => event.key === " " || event.key === "Enter";
hold.addEventListener("keydown", (event) => { if (isPressKey(event)) { event.preventDefault(); if (!event.repeat) press(); } });
hold.addEventListener("keyup", (event) => { if (isPressKey(event)) { event.preventDefault(); letGo(); } });
// Assistive tech sends a click with no pointer or key event.
hold.addEventListener("click", (event) => { if (event.detail === 0 && event.pointerType !== "mouse") press(); });

$("file").addEventListener("change", async (event) => {
  const [file] = event.target.files;
  if (file && state.model) await useBytes(await file.arrayBuffer());
  event.target.value = "";
});

// ---------- example clips, accuracy, language ----------

function selectClip(clip) {
  state.clip = clip;
  document.querySelectorAll(".clip").forEach((button, i) => button.setAttribute("aria-pressed", String(state.metrics.samples[i] === clip)));
}

function renderClips() {
  $("clips").replaceChildren(...state.metrics.samples.map((clip) => {
    const button = document.createElement("button"), thumb = document.createElement("canvas"), name = document.createElement("strong"), about = document.createElement("span");
    button.type = "button";
    button.className = "clip";
    button.setAttribute("aria-pressed", String(clip === state.clip));
    name.textContent = t().contexts[clip.label];
    about.textContent = `${BREEDS[clip.breed]}, ${t().seconds(clip.samples.length / SAMPLE_RATE)}`;
    button.append(thumb, name, about);
    button.addEventListener("click", () => {
      if (recording) return;
      selectClip(clip);
      setStatus("privacy");
      present(analyse(clip.samples, clip.label), { sound: true });
      if (innerWidth <= 860) document.querySelector(".chat").scrollIntoView({ block: "center" });
    });
    requestAnimationFrame(() => drawThumb(thumb, envelope(clip.samples, 14)));
    return button;
  }));
}

const FACE = '<svg viewBox="0 0 60 54" aria-hidden="true"><path d="M6 4c1-4 5-4 7-1l9 8h16l9-8c2-3 6-3 7 1 2 8 3 14 3 22 0 16-11 26-27 26S3 42 3 26C3 18 4 12 6 4z" fill="#f5943a"/><circle cx="20" cy="28" r="3.5" fill="#1e1a45"/><circle cx="40" cy="28" r="3.5" fill="#1e1a45"/><path d="M27 34h6l-3 4z" fill="#e0607f"/></svg>';

function renderRace() {
  const values = [0.976, state.metrics.known_cats_new_clips.accuracy, state.metrics.unseen_cats.accuracy];
  $("race").replaceChildren(...values.map((value, i) => {
    const lane = document.createElement("div");
    lane.className = "lane";
    if (i === 0) lane.dataset.wrong = "";
    lane.innerHTML = `<p><b></b><span></span></p><div class="track"><div class="runner" style="width:${value * 100}%">${FACE}</div></div>`;
    lane.querySelector("b").textContent = t().percent(value);
    lane.querySelector("span").textContent = t().race[i];
    return lane;
  }));
}

function setLanguage(lang) {
  state.lang = lang;
  document.documentElement.lang = lang;
  for (const [attribute, read, write] of [
    ["t", (el) => el.textContent, (el, v) => { el.textContent = v; }],
    ["tLabel", (el) => el.getAttribute("aria-label"), (el, v) => el.setAttribute("aria-label", v)],
  ]) {
    const selector = attribute === "t" ? "[data-t]" : "[data-t-label]";
    document.querySelectorAll(selector).forEach((el) => {
      const key = el.dataset[attribute];
      if (!original.has(key)) original.set(key, read(el));
      write(el, copy[lang][key] ?? original.get(key));
    });
  }
  document.querySelectorAll("[data-h]").forEach((el) => { el.innerHTML = headingMarkup(el.dataset.h, lang); });
  const button = $("lang"), other = lang === "id" ? "en" : "id";
  button.lang = other;
  button.textContent = other === "en" ? "English" : "Indonesia";
  button.setAttribute("aria-label", other === "en" ? "Switch to English" : "Ganti ke Bahasa Indonesia");
  setStatus(state.status);
  setHold(Boolean(recording));
  if (!state.metrics) return;
  renderClips();
  renderRace();
  renderScores();
  renderStream();
  if (!$("cat").hasAttribute("data-busy")) renderMessage();
}

$("lang").addEventListener("click", () => {
  const lang = state.lang === "id" ? "en" : "id";
  try { localStorage.setItem("lang", lang); } catch { /* private mode */ }
  setLanguage(lang);
});
document.querySelectorAll("[data-tone]").forEach((button) => button.addEventListener("click", () => {
  state.tone = button.dataset.tone;
  document.querySelectorAll("[data-tone]").forEach((b) => b.setAttribute("aria-pressed", String(b === button)));
  if (!$("cat").hasAttribute("data-busy")) renderMessage();
  renderStream();
}));
let resizing;
addEventListener("resize", () => {
  clearTimeout(resizing);
  resizing = setTimeout(() => { if (!$("cat").hasAttribute("data-busy")) rest(); renderDetails(); }, 120);
});

async function start() {
  let saved = null;
  try { saved = localStorage.getItem("lang"); } catch { /* private mode */ }
  setLanguage(saved === "id" ? "id" : "en");
  rest();
  const get = async (path) => {
    const response = await fetch(`${import.meta.env.BASE_URL}${path}`);
    if (!response.ok) throw new Error(`${path}: ${response.status}`);
    return response;
  };
  try {
    const [model, metrics] = await Promise.all(["model/model.json", "model/metrics.json"].map(async (p) => (await get(p)).json()));
    await Promise.all(metrics.samples.map(async (clip) => {
      clip.samples = await decode(await (await get(`samples/${clip.file}`)).arrayBuffer());
    }));
    Object.assign(state, { model, metrics });
  } catch (error) {
    console.error(error);
    return setStatus("load");
  }
  state.examples = state.metrics.samples.map((clip) => analyse(clip.samples, clip.label));
  state.clip = state.metrics.samples[0];
  setLanguage(state.lang);
  present(analyse(state.clip.samples, state.clip.label), { sound: false });
}
start();
