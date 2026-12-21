// Attribute filtering on a max-tree (Berger et al.), 4-connected. Thinning is read from the tree of f,
// thickening from the tree of 255 - f. A pixel keeps the highest level at which its component passes (eq. 2.1).
function maxTree(f, w, h) {
  const n = f.length, count = new Int32Array(257), order = new Int32Array(n);
  for (let i = 0; i < n; i++) count[f[i] + 1]++;
  for (let v = 1; v <= 256; v++) count[v] += count[v - 1];
  for (let i = 0; i < n; i++) order[count[f[i]]++] = i;           // darkest first
  const parent = new Int32Array(n), zpar = new Int32Array(n).fill(-1);
  const find = x => { while (zpar[x] !== x) { zpar[x] = zpar[zpar[x]]; x = zpar[x]; } return x; };
  for (let k = n - 1; k >= 0; k--) {
    const p = order[k], x = p % w;
    parent[p] = zpar[p] = p;
    for (const q of [x > 0 ? p - 1 : -1, x < w - 1 ? p + 1 : -1, p - w, p + w]) {
      if (q < 0 || q >= n || zpar[q] < 0) continue;
      const r = find(q);
      if (r !== p) parent[r] = zpar[r] = p;
    }
  }
  for (let k = 0; k < n; k++) { const p = order[k], q = parent[p]; if (f[parent[q]] === f[q]) parent[p] = parent[q]; }
  const area = new Float64Array(n).fill(1), sx = new Float64Array(n), sy = new Float64Array(n), ss = new Float64Array(n);
  for (let p = 0; p < n; p++) { const x = p % w, y = (p - x) / w; sx[p] = x; sy[p] = y; ss[p] = x * x + y * y; }
  for (let k = n - 1; k > 0; k--) { const p = order[k], q = parent[p]; area[q] += area[p]; sx[q] += sx[p]; sy[q] += sy[p]; ss[q] += ss[p]; }
  const moment = new Float64Array(n);                               // Hu's first moment invariant
  for (let p = 0; p < n; p++) moment[p] = (ss[p] - (sx[p] * sx[p] + sy[p] * sy[p]) / area[p]) / (area[p] * area[p]);
  return { f, order, parent, area, moment };
}

function filterImage(t, attribute, lambda) {
  const { f, order, parent } = t, a = t[attribute], out = new Uint8Array(f.length);
  out[order[0]] = f[order[0]];
  for (let k = 1; k < f.length; k++) {
    const p = order[k], q = parent[p];
    out[p] = f[q] !== f[p] && a[p] >= lambda ? f[p] : out[q];
  }
  return out;
}

function levelAt(t, p, attribute, lambda) {
  const { f, parent } = t, a = t[attribute], root = t.order[0];
  if (f[parent[p]] === f[p]) p = parent[p];                         // the pixel's own component
  while (p !== root && a[p] < lambda) p = parent[p];
  return f[p];
}

if (typeof module !== "undefined") module.exports = { maxTree, filterImage, levelAt };
