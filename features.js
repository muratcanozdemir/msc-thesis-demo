// The 148 profile values of every pixel, in the thesis's order, using the demo's own filters.
const fs = require("fs"), { maxTree, filterImage } = require("./profiles.js");
const w = 340, h = 610, N = w * h, pcs = fs.readFileSync(__dirname + "/features/pcs.bin");
const AREA = [770, 1538, 2307, 3076, 3846, 4615, 5384, 6153, 6923, 7692, 8461, 9230, 9999, 10769], MOMENT = JSON.parse(process.env.MOMENT || "[0.18, 0.2, 0.22, 0.25]");
// RULE=subtractive (train.py, patch tests 4 and 5) filters with the letter's subtractive rule instead: a removed component's contrast is taken
// from everything inside it. The two rules agree for area and can differ for moment of inertia. Default: direct (eq. 2.1).
function subtractive(t, attribute, lambda) {
  const { f, order, parent } = t, a = t[attribute], out = new Uint8Array(f.length);
  out[order[0]] = f[order[0]];
  for (let k = 1; k < f.length; k++) {
    const p = order[k], q = parent[p];
    out[p] = out[q] + (f[q] !== f[p] && a[p] >= lambda ? f[p] - f[q] : 0);
  }
  return out;
}
const filter = process.env.RULE === "subtractive" ? subtractive : filterImage;
const area = [], moment = [];
for (let c = 0; c < 4; c++) {
  const f = Uint8Array.from(pcs.subarray(c * N, (c + 1) * N));
  const lo = maxTree(f, w, h), hi = maxTree(f.map(v => 255 - v), w, h);
  const thick = (a, l) => filter(hi, a, l).map(v => 255 - v), thin = (a, l) => filter(lo, a, l);
  area.push(...[...AREA].reverse().map(l => thick("area", l)), f, ...AREA.map(l => thin("area", l)));
  moment.push(...[...MOMENT].reverse().map(l => thick("moment", l)), ...MOMENT.map(l => thin("moment", l)));
}
fs.writeFileSync(__dirname + "/features/profiles.bin", Buffer.concat([...area, ...moment]));
console.log(area.length, moment.length);
