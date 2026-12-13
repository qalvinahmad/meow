const INK = "#1e1a45", GINGER = "#f5943a", STRIPE = "#a9480f", BLUE = "#8e9be8";

/** Size a canvas to its box at device resolution; returns [context, width, height]. */
function prepare(canvas) {
  const ratio = devicePixelRatio || 1, width = canvas.clientWidth, height = canvas.clientHeight;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const context = canvas.getContext("2d");
  context.scale(ratio, ratio);
  return [context, width, height];
}

/** RMS level of `count` equal slices, scaled so the loudest is 1. */
export function envelope(samples, count) {
  const size = samples.length / count;
  const levels = Array.from({ length: count }, (_, i) => {
    const part = samples.slice(Math.floor(i * size), Math.floor((i + 1) * size));
    return Math.sqrt(part.reduce((a, v) => a + v * v, 0) / part.length);
  });
  const top = Math.max(...levels, 1e-6);
  return levels.map((l) => l / top);
}

/** Tabby stripes hanging from the cat's back. Their length is the loudness. */
export function drawStripes(canvas, levels, progress) {
  const [c, width, height] = prepare(canvas);
  const gap = 11, left = 26, right = 74;
  const count = Math.max(1, Math.floor((width - left - right) / gap));
  c.fillStyle = STRIPE;
  for (let i = 0; i < count; i++) {
    const at = i / count;
    const coat = 0.2 + 0.1 * Math.sin(i * 1.7) * Math.cos(i * 0.6); // the cat's own pattern
    const heard = levels && at <= progress;
    const length = height * (heard ? 0.06 + 0.84 * levels[Math.floor(at * levels.length)] : coat);
    const x = left + i * gap, half = gap * 0.27;
    c.beginPath();
    c.moveTo(x - half, 0);
    c.quadraticCurveTo(x - half, length * 0.75, x + 2, length);
    c.quadraticCurveTo(x + half + 1, length * 0.7, x + half, 0);
    c.fill();
  }
}

export function drawThumb(canvas, levels) {
  const [c, width, height] = prepare(canvas);
  const step = width / levels.length;
  c.fillStyle = GINGER;
  levels.forEach((level, i) => {
    const h = Math.max(4, level * height);
    c.beginPath();
    c.roundRect(i * step + 1, (height - h) / 2, step - 2, h, 2);
    c.fill();
  });
}

const RAMP = [[30, 26, 69], [110, 60, 130], [224, 96, 127], [245, 148, 58], [255, 233, 207]];

export function drawSpectrogram(canvas, frames) {
  const [c, width, height] = prepare(canvas);
  const bins = frames[0].length;
  const db = frames.map((f) => Array.from(f, (p) => 10 * Math.log10(p + 1e-10)));
  const top = Math.max(...db.map((f) => Math.max(...f)));
  const image = new ImageData(frames.length, bins);
  db.forEach((frame, x) => frame.forEach((value, k) => {
    const level = Math.max(0, Math.min(0.999, 1 + (value - top) / 60)) * (RAMP.length - 1);
    const i = Math.floor(level), mix = level - i, at = ((bins - 1 - k) * frames.length + x) * 4;
    for (let n = 0; n < 3; n++) image.data[at + n] = RAMP[i][n] + mix * (RAMP[i + 1][n] - RAMP[i][n]);
    image.data[at + 3] = 255;
  }));
  const small = document.createElement("canvas");
  small.width = frames.length;
  small.height = bins;
  small.getContext("2d").putImageData(image, 0, 0);
  c.drawImage(small, 0, 0, width, height);
  c.fillStyle = "#fff";
  c.font = "500 13px Involve, sans-serif";
  c.fillText("4 kHz", 10, 20);
  c.fillText("0", 10, height - 10);
}

export function drawFeatures(canvas, z) {
  const [c, width, height] = prepare(canvas);
  const step = width / z.length, middle = height / 2;
  z.forEach((value, i) => {
    const h = (Math.min(3, Math.abs(value)) / 3) * (middle - 4);
    c.fillStyle = value > 0 ? GINGER : BLUE;
    c.fillRect(i * step + 1, value > 0 ? middle - h : middle, Math.max(1, step - 2), h);
  });
  c.fillStyle = INK;
  c.fillRect(0, middle - 1, width, 2);
}
