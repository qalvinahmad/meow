// Node's built-in runner: node --test tests/
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { classify } from "../web/src/classifier.js";
import { extract } from "../web/src/features.js";

const read = (path) => readFileSync(new URL(path, import.meta.url));
const model = JSON.parse(read("../web/public/model/model.json"));
const fixtures = JSON.parse(read("fixtures/parity.json"));

/** 16-bit mono PCM samples from a WAV file. */
function pcm(buffer) {
  let at = 12;
  while (buffer.toString("ascii", at, at + 4) !== "data") at += 8 + buffer.readUInt32LE(at + 4);
  const size = buffer.readUInt32LE(at + 4);
  return Float64Array.from({ length: size / 2 }, (_, i) => buffer.readInt16LE(at + 8 + i * 2) / 32768);
}

for (const { file, features, proba } of fixtures) {
  test(`browser matches Python on ${file}`, () => {
    const samples = pcm(read(`../web/public/samples/${file}`));
    extract(samples, model).forEach((value, i) => {
      assert.ok(Math.abs(value - features[i]) <= 1e-4 * Math.max(1, Math.abs(features[i])), `feature ${i}: ${value} vs ${features[i]}`);
    });
    const { scores } = classify(samples, model);
    model.classes.forEach((c, i) => assert.ok(Math.abs(scores[c] - proba[i]) < 0.005, `${c}: ${scores[c]} vs ${proba[i]}`));
  });
}

test("silence is an error, not a prediction", () => {
  assert.throws(() => extract(new Float64Array(8000), model), { code: "silent" });
  assert.throws(() => extract(new Float64Array(100), model), { code: "short" });
});
