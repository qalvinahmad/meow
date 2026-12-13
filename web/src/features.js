// Port of browser_model/features.py. Change both together: tests/features.test.mjs
// fails if their numbers drift apart.

export const SAMPLE_RATE = 8000;
export const N_FFT = 512;
export const HOP = 128;
const BINS = N_FFT / 2 + 1;
const TRIM_DB = 30;

const WINDOW = Float64Array.from({ length: N_FFT }, (_, n) => 0.5 - 0.5 * Math.cos((2 * Math.PI * n) / N_FFT));
const FREQS = Float64Array.from({ length: BINS }, (_, k) => (k * SAMPLE_RATE) / N_FFT);

/** In-place radix-2 FFT. */
function fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const angle = (-2 * Math.PI) / len;
    for (let i = 0; i < n; i += len) {
      for (let k = 0; k < len / 2; k++) {
        const wr = Math.cos(angle * k), wi = Math.sin(angle * k);
        const a = i + k, b = a + len / 2;
        const xr = re[b] * wr - im[b] * wi, xi = re[b] * wi + im[b] * wr;
        re[b] = re[a] - xr; im[b] = im[a] - xi;
        re[a] += xr; im[a] += xi;
      }
    }
  }
}

/** Power spectrum of every full frame, as an array of Float64Array(257). */
export function spectrogram(x) {
  const frames = [];
  for (let start = 0; start + N_FFT <= x.length; start += HOP) {
    const re = new Float64Array(N_FFT), im = new Float64Array(N_FFT);
    for (let n = 0; n < N_FFT; n++) re[n] = x[start + n] * WINDOW[n];
    fft(re, im);
    frames.push(Float64Array.from({ length: BINS }, (_, k) => re[k] ** 2 + im[k] ** 2));
  }
  return frames;
}

const sum = (v) => v.reduce((a, b) => a + b, 0);
const mean = (v) => sum(v) / v.length;
function std(v) {
  const m = mean(v);
  return Math.sqrt(mean(v.map((a) => (a - m) ** 2)));
}
function percentile(v, p) {
  const s = [...v].sort((a, b) => a - b);
  const at = (p / 100) * (s.length - 1), low = Math.floor(at);
  return s[low] + (at - low) * ((s[low + 1] ?? s[low]) - s[low]);
}
const summary = (v) => [mean(v), std(v), percentile(v, 10), percentile(v, 50), percentile(v, 90)];

export class AudioError extends Error {
  constructor(code) { super(code); this.code = code; }
}

/** 80 features from a mono 8 kHz signal. `model` supplies the mel bank and DCT. */
export function extract(samples, model) {
  if (samples.length < N_FFT * 4) throw new AudioError("short");
  let peak = 0;
  for (const s of samples) peak = Math.max(peak, Math.abs(s));
  if (peak < 1e-4) throw new AudioError("silent");

  let power = spectrogram(Float64Array.from(samples, (s) => s / peak));
  let level = power.map((p) => 10 * Math.log10(sum(p) + 1e-10));
  const floor = Math.max(...level) - TRIM_DB;
  power = power.filter((_, i) => level[i] > floor);
  level = level.filter((l) => l > floor);
  if (power.length < 4) throw new AudioError("silent");

  const mfcc = power.map((p) => {
    const mel = model.mel.map(([first, weights]) => {
      let e = 0;
      for (let k = 0; k < weights.length; k++) e += weights[k] * p[first + k];
      return Math.log(e + 1e-6);
    });
    return model.dct.map((row) => row.reduce((acc, c, n) => acc + c * mel[n], 0));
  });

  const centroid = [], spread = [], peakHz = [], flatness = [];
  for (const p of power) {
    const total = sum(p);
    let c = 0, best = 2, logs = 0;
    for (let k = 0; k < BINS; k++) {
      c += (p[k] / total) * FREQS[k];
      logs += Math.log(p[k] + 1e-9);
      if (k > 2 && p[k] > p[best]) best = k;
    }
    let s = 0;
    for (let k = 0; k < BINS; k++) s += (p[k] / total) * (FREQS[k] - c) ** 2;
    centroid.push(c);
    spread.push(Math.sqrt(s));
    peakHz.push(FREQS[best]);
    flatness.push(Math.exp(logs / BINS) / (total / BINS));
  }

  const column = (i) => mfcc.map((row) => row[i]);
  const delta = (v) => v.slice(1).map((a, i) => a - v[i]);
  const coefficients = Array.from({ length: model.dct.length }, (_, i) => column(i));
  return [
    ...coefficients.slice(1).map(mean),
    ...coefficients.slice(1).map(std),
    ...coefficients.map((c) => std(delta(c))),
    ...summary(centroid), ...summary(spread), ...summary(peakHz), ...summary(flatness),
    (power.length * HOP) / SAMPLE_RATE,
    std(level),
  ];
}
