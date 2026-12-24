// The 148 profile values of every pixel, in the thesis's order, using the demo's own filters.
const fs = require("fs"), { maxTree, filterImage } = require("./profiles.js");
const w = 340, h = 610, N = w * h, pcs = fs.readFileSync(__dirname + "/features/pcs.bin");
const AREA = [770, 1538, 2307, 3076, 3846, 4615, 5384, 6153, 6923, 7692, 8461, 9230, 9999, 10769], MOMENT = JSON.parse(process.env.MOMENT || "[0.18, 0.2, 0.22, 0.25]");
const area = [], moment = [];
for (let c = 0; c < 4; c++) {
  const f = Uint8Array.from(pcs.subarray(c * N, (c + 1) * N));
  const lo = maxTree(f, w, h), hi = maxTree(f.map(v => 255 - v), w, h);
  const thick = (a, l) => filterImage(hi, a, l).map(v => 255 - v), thin = (a, l) => filterImage(lo, a, l);
  area.push(...[...AREA].reverse().map(l => thick("area", l)), f, ...AREA.map(l => thin("area", l)));
  moment.push(...[...MOMENT].reverse().map(l => thick("moment", l)), ...MOMENT.map(l => thin("moment", l)));
}
fs.writeFileSync(__dirname + "/features/profiles.bin", Buffer.concat([...area, ...moment]));
console.log(area.length, moment.length);
