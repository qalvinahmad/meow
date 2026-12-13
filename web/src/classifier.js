// RBF SVM with softmax calibration, evaluated from the weights in model/model.json.
import { extract } from "./features.js";

export function classify(samples, model) {
  const z = extract(samples, model).map((v, i) => (v - model.mean[i]) / model.scale[i]);

  const kernel = model.supportVectors.map((sv) => {
    let distance = 0;
    for (let i = 0; i < z.length; i++) distance += (sv[i] - z[i]) ** 2;
    return Math.exp(-model.gamma * distance);
  });
  const dot = (a, b) => a.reduce((acc, v, i) => acc + v * b[i], 0);
  const pairs = model.coef.map((row, i) => dot(row, kernel) + model.intercept[i]);
  const logits = model.calibration.coef.map((row, i) => dot(row, pairs) + model.calibration.intercept[i]);

  const top = Math.max(...logits);
  const exps = logits.map((l) => Math.exp(l - top));
  const total = exps.reduce((a, b) => a + b, 0);
  const scores = Object.fromEntries(model.classes.map((c, i) => [c, exps[i] / total]));
  const label = model.classes[logits.indexOf(top)];
  return { label, scores };
}
