const $ = id => document.getElementById(id);
const { w, h, bands, pal } = DATA, N = w * h;
const NAMES = ["unlabelled", "asphalt", "meadows", "gravel", "trees", "metal sheets", "bare soil", "bitumen", "bricks", "shadows"];
const AREA = [770, 1538, 2307, 3076, 3846, 4615, 5384, 6153, 6923, 7692, 8461, 9230, 9999, 10769];
const MOMENT = [0.18, 0.2, 0.22, 0.25];
const TESTS = ["spectrum", "9×9 patch, 4 PCs", "area profiles", "area + moment", "+ spectrum"];
let cube, pcs, gt, train, rgb, trees, pixel = 300 * w + 170, view = "rgb", show = "map", sel = [2, 4], maps = [];
let runMaps = [], trainMask, show2 = "map", sel2 = [2, 4];

async function pixels(uri) {
  const img = new Image(); img.src = uri; await img.decode();
  const c = document.createElement("canvas"); c.width = w; c.height = h;
  const x = c.getContext("2d", { willReadFrequently: true }); x.drawImage(img, 0, 0);
  return x.getImageData(0, 0, w, h).data;
}
const channel = d => Uint8Array.from({ length: N }, (_, i) => d[4 * i]);

function paint(id, colour, box) {
  const c = $(id), x = c.getContext("2d");
  const [ox, oy] = box || [0, 0], im = x.createImageData(c.width, c.height);
  for (let r = 0; r < c.height; r++) for (let k = 0; k < c.width; k++) {
    const p = (r + oy) * w + k + ox, o = 4 * (r * c.width + k), v = colour(p);
    im.data.set([v[0], v[1], v[2], 255], o);
  }
  x.putImageData(im, 0, 0);
}
// display only: stretch between the component's 1st and 99th percentiles
const grey = (a, from) => {
  const s = Uint8Array.from(from).sort(), lo = s[s.length / 100 | 0], k = 255 / Math.max(1, s[s.length * .99 | 0] - lo);
  return p => { const v = Math.max(0, Math.min(255, (a[p] - lo) * k)); return [v, v, v]; };
};
const press = (attr, value) => document.querySelectorAll(`[data-${attr}]`).forEach(b => b.setAttribute("aria-pressed", b.dataset[attr] === value));

function drawScene() {
  paint("scene", p => view === "rgb" ? [rgb[4 * p], rgb[4 * p + 1], rgb[4 * p + 2]] : view === "gt" ? pal[gt[p]] : [train[4 * p], train[4 * p + 1], train[4 * p + 2]]);
  const x = $("scene").getContext("2d"), px = pixel % w, py = (pixel - px) / w;
  x.strokeStyle = "#fff"; x.lineWidth = 2; x.strokeRect(px - 5, py - 5, 11, 11);
}

// line chart of one or more groups of values laid side by side
function chart(id, groups, names, top) {
  const c = $(id), x = c.getContext("2d"), ink = getComputedStyle(document.body).color;
  const W = c.width, H = c.height, left = 34, gw = (W - left) / groups.length, y = v => H - 16 - v / top * (H - 24);
  x.clearRect(0, 0, W, H); x.font = '11px "IBM Plex Sans", system-ui'; x.fillStyle = ink; x.strokeStyle = ink;
  for (const v of [0, top / 2, top]) { x.fillText(Math.round(v), 2, y(v) + 4); x.globalAlpha = .15; x.fillRect(left, y(v), W, 1); x.globalAlpha = 1; }
  groups.forEach((g, i) => {
    const x0 = left + i * gw;
    x.fillText(names[i], x0 + 4, H - 3);
    x.strokeStyle = getComputedStyle(document.documentElement).getPropertyValue("--accent");
    x.lineWidth = 2; x.beginPath();
    g.forEach((v, k) => x[k ? "lineTo" : "moveTo"](x0 + 4 + k / (g.length - 1) * (gw - 10), y(v)));
    x.stroke();
  });
}

function profile(c, attribute, list, original) {
  const [lo, hi] = trees[c];
  const thick = [...list].reverse().map(l => 255 - levelAt(hi, pixel, attribute, l));
  const thin = list.map(l => levelAt(lo, pixel, attribute, l));
  return original ? [...thick, lo.f[pixel], ...thin] : [...thick, ...thin];
}

function drawPixel() {
  const px = pixel % w, py = (pixel - px) / w;
  $("where").innerHTML = `<b>Row ${py}, column ${px}</b> · ${NAMES[gt[pixel]]}`;
  const spec = Array.from(cube.subarray(pixel * bands, (pixel + 1) * bands), v => v * DATA.max / 255);
  chart("spectrum", [spec], ["band 1 → 103 (about 430–860 nm)"], Math.ceil(Math.max(...spec, 1000) / 1000) * 1000);
  const names = [1, 2, 3, 4].map(i => `PC ${i}`);
  chart("area", [0, 1, 2, 3].map(c => profile(c, "area", AREA, true)), names, 255);
  chart("moment", [0, 1, 2, 3].map(c => profile(c, "moment", MOMENT, false)), names, 255);
  $("vectors").textContent = "Input lengths in the thesis: spectrum 103 · 9×9×4 patch 324 · area profiles 116 · with moments 148 · with spectrum 251.";
}

function drawFilter() {
  const c = +$("pc").value, attribute = $("attr").value, list = attribute === "area" ? AREA : MOMENT;
  $("level").max = list.length - 1;
  const l = list[Math.min(+$("level").value, list.length - 1)], [lo, hi] = trees[c];
  $("lambda").textContent = `keep regions with ${attribute === "area" ? "area" : "moment"} ≥ ${l}`;
  const thin = filterImage(lo, attribute, l), thickInv = filterImage(hi, attribute, l), thick = thickInv.map(v => 255 - v);
  const px = pixel % w, py = (pixel - px) / w;
  const box = [Math.max(0, Math.min(w - 50, px - 25)), Math.max(0, Math.min(h - 50, py - 25))];
  for (const [id, a] of [["thick", thick], ["orig", pcs[c]], ["thin", thin]]) { const colour = grey(a, pcs[c]); paint(id, colour); paint("z" + id, colour, box); }
}

// share of each cover's pixels the map gets right; `skip` marks pixels left out
function coverTable(id, a, skip) {
  const total = Array(10).fill(0), hit = Array(10).fill(0);
  for (let p = 0; p < N; p++) if (gt[p] && !skip?.[p]) { total[gt[p]]++; if (a[p] === gt[p]) hit[gt[p]]++; }
  $(id).innerHTML = `<tr><th>Cover</th><th>${skip ? "Test pixels" : "Pixels"}</th><th>Right</th></tr>` +
    NAMES.slice(1).map((n, i) => `<tr><td>${n}</td><td>${total[i + 1]}</td><td>${(100 * hit[i + 1] / total[i + 1]).toFixed(1)}%</td></tr>`).join("");
}

function drawMap() {
  const [m, t] = sel, info = DATA.maps[m][t], a = maps[m][t];
  paint("map", p => show === "gt" ? pal[gt[p]] : show === "map" ? pal[a[p]]
    : !gt[p] ? [0, 0, 0] : a[p] === gt[p] ? [70, 80, 90] : [255, 70, 70]);
  document.querySelectorAll("#grid td[data-m]").forEach(d => d.classList.toggle("on", +d.dataset.m === m && +d.dataset.t === t));
  const gap = Math.abs(info.fig - info.paper) > 0.01;
  $("chosen").innerHTML = `<b>${DATA.models[m]}, test ${t + 1}</b> · printed kappa ${info.paper.toFixed(4)} · kappa of the printed map ${info.fig.toFixed(4)}` + ` · overall accuracy ${(100 * info.oa).toFixed(1)}%` +
    (gap ? `<br><span class="dim">The figure and the table differ here. The map may come from another saved model.</span>` : "") +
    (info.twin.length ? `<br><span class="dim">This figure is pixel for pixel the same as ${info.twin.join(", ")}.</span>` : "");
  coverTable("classes", a);
}

// the networks retrained for this demo: kappa and accuracy are counted on test pixels only
function drawRun() {
  const [m, t] = sel2, info = RUNS.runs[m][t], a = runMaps[m][t];
  paint("map2", p => show2 === "gt" ? pal[gt[p]] : show2 === "map" ? pal[a[p]]
    : !gt[p] ? [0, 0, 0] : trainMask[p] ? [40, 90, 170] : a[p] === gt[p] ? [70, 80, 90] : [255, 70, 70]);
  document.querySelectorAll("#grid2 td[data-m]").forEach(d => d.classList.toggle("on", +d.dataset.m === m && +d.dataset.t === t));
  $("chosen2").innerHTML = `<b>${RUNS.models[m]}, test ${t + 1}</b> · kappa ${info.kappa.toFixed(4)} · overall accuracy ${(100 * info.oa).toFixed(1)}% (test pixels)` +
    ` · kappa on all labelled pixels ${info.kappa_all.toFixed(4)} · ${info.minutes.toFixed(0)} min to train` +
    (info.classes < 4 ? `<br><span class="dim">This network never learned: it names only ${info.classes} of the nine covers.</span>` : "");
  coverTable("classes2", a, trainMask);
}

function table2() {
  const mean = v => v.reduce((x, y) => x + y.kappa, 0) / v.length;
  $("grid2").innerHTML = "<tr><th>Classifier</th>" + TESTS.map((n, i) => `<th>Test ${i + 1}<br><small>${n}</small></th>`).join("") + "<th>Mean</th></tr>" +
    RUNS.models.map((n, m) => `<tr><td>${n}</td>` + RUNS.runs[m].map((v, t) => `<td data-m="${m}" data-t="${t}" tabindex="0"${v.classes < 4 ? ' class="dim"' : ""}>${v.kappa.toFixed(4)}</td>`).join("") + `<td>${mean(RUNS.runs[m]).toFixed(4)}</td></tr>`).join("");
}

function table() {
  const extra = { "Softmax": [.5635, .6174, .7022, .8209, .8361], "CNN + forest": [.5761, .6117, .8535, .8514, .7962] };
  const rows = DATA.models.map((n, m) => `<tr><td>${n}</td>` + DATA.maps[m].map((v, t) => `<td data-m="${m}" data-t="${t}" tabindex="0">${v.paper.toFixed(4)}</td>`).join("") + "</tr>");
  $("grid").innerHTML = "<tr><th>Classifier</th>" + TESTS.map((n, i) => `<th>Test ${i + 1}<br><small>${n}</small></th>`).join("") + "</tr>" + rows.join("") +
    Object.entries(extra).map(([n, v]) => `<tr class="dim"><td>${n}</td>${v.map(x => `<td>${x.toFixed(4)}</td>`).join("")}</tr>`).join("");
}

function at(event, canvas) {
  const r = canvas.getBoundingClientRect();
  const x = Math.min(w - 1, Math.max(0, Math.floor((event.clientX - r.left) / r.width * w)));
  return Math.min(h - 1, Math.max(0, Math.floor((event.clientY - r.top) / r.height * h))) * w + x;
}

// one section per tab; the address keeps the choice, so a tab can be linked to
const tabs = [...document.querySelectorAll("[data-tab]")];
function openTab(tab) {
  for (const b of tabs) {
    b.setAttribute("aria-selected", b === tab); b.tabIndex = b === tab ? 0 : -1;
    $("panel-" + b.dataset.tab).hidden = b !== tab;
  }
  $("legend").hidden = tab.dataset.tab === "networks";   // no map there
}
const fromAddress = () => openTab(tabs.find(b => "#" + b.dataset.tab === location.hash) || tabs[0]);
tabs.forEach((b, i) => {
  b.onclick = () => { openTab(b); history.replaceState(null, "", "#" + b.dataset.tab); };
  b.onkeydown = e => {
    const step = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
    if (step) { const next = tabs[(i + step + tabs.length) % tabs.length]; next.click(); next.focus(); }
  };
});
addEventListener("hashchange", fromAddress);
fromAddress();

// ---------------------------------------------------------------- the network diagrams, as train.py builds them
const conv = (out, k, o = {}) => ({ kind: "conv", out, k, s: 1, p: 0, g: 1, ...o });
const pool = (k, s, o = {}) => ({ kind: "pool", k, s, p: 0, ...o });
const fc = (out, drop) => ({ kind: "fc", out, drop });
// inception widths: 1×1; 1×1 then 3; 1×1 then 5; pool then 1×1
const inc = (...widths) => ({ kind: "inception", widths });
const gpool = { kind: "gpool" };
const alexPool = pool(3, 2, { ceil: true }), modPool = pool(2, 1);
const NETS = [
  ["AlexNet", "The 2012 ImageNet network, turned from two dimensions into one.",
    [conv(96, 11, { s: 4, lrn: true }), alexPool, conv(256, 5, { p: 2, g: 2, lrn: true }), alexPool, conv(384, 3, { p: 1, lrn: true }),
      conv(384, 3, { p: 1, g: 2, lrn: true }), conv(256, 3, { p: 1, g: 2, lrn: true }), alexPool, fc(4096, .5), fc(4096, .5), fc(9)]],
  ["GoogLeNet", "Deep and narrow: nine inception modules, each looking at several widths at once.",
    [conv(64, 7, { s: 2, p: 3 }), pool(3, 2, { ceil: true, lrn: true }), conv(64, 1), conv(192, 3, { p: 1, lrn: true }), pool(3, 2, { ceil: true }),
      inc(64, 96, 128, 16, 32, 32), inc(128, 128, 192, 32, 96, 64), pool(3, 2, { ceil: true }),
      inc(192, 96, 208, 16, 48, 64), inc(160, 112, 224, 24, 64, 64), inc(128, 128, 256, 24, 64, 64), inc(112, 144, 288, 32, 64, 64),
      inc(256, 160, 320, 32, 128, 128), pool(3, 2, { ceil: true }), inc(256, 160, 320, 32, 128, 128), inc(384, 192, 384, 48, 128, 128),
      gpool, fc(9, .4)]],
  ["modAlexNet", "The thesis's change to AlexNet: width 5 everywhere and pooling that barely shrinks, to keep neighbouring values apart.",
    [conv(100, 5, { lrn: true }), modPool, conv(100, 5, { p: 2, g: 2, lrn: true }), modPool, conv(100, 5, { p: 1, lrn: true }),
      conv(100, 5, { p: 1, g: 2, lrn: true }), conv(100, 5, { p: 1, g: 2, lrn: true }), modPool, fc(4096, .7), fc(4096, .7), fc(9)]],
  ["ConfNet", "A lightweight cut of AlexNet: two convolutions and small fully connected layers.",
    [conv(10, 5), pool(3, 3), conv(20, 5), pool(3, 2), fc(100, .6), fc(100, .6), fc(9)]],
  ["patches", "A small two-dimensional network over a 9 × 9 neighbourhood. A stand-in: the thesis does not name its network.",
    [conv(64, 3), conv(128, 3), fc(256, .5), fc(9)]],
];
const LENGTHS = [103, 324, 116, 148, 251], CHANNELS = [103, 4, 36, 36, 68];

// output size and weight count of every layer, for an input of `channels` × `side` (squared if `flat`)
function shapes(layers, channels, side, square) {
  let c = channels, n = side, flat = 0;
  return layers.map(l => {
    let weights = 0;
    const size = () => (l.ceil ? Math.ceil : Math.floor)((n + 2 * l.p - l.k) / l.s) + 1;
    if (l.kind === "conv") { weights = (c / l.g * l.k ** (square ? 2 : 1) + 1) * l.out; n = size(); c = l.out; }
    else if (l.kind === "pool") n = size();
    else if (l.kind === "inception") {
      const [a, r3, b3, r5, b5, p] = l.widths;
      weights = (c + 1) * (a + r3 + r5 + p) + (3 * r3 + 1) * b3 + (5 * r5 + 1) * b5; c = a + b3 + b5 + p;
    } else if (l.kind === "gpool") n = 1;
    else { const into = flat || c * n ** (square ? 2 : 1); weights = (into + 1) * l.out; flat = l.out; }
    return { ...l, weights, shape: flat ? `${flat}` : square ? `${c} × ${n} × ${n}` : `${c} × ${n}` };
  });
}

function drawNets() {
  const t = +$("input").value;
  const box = (kind, title, detail, shape) => `<li><div class="box ${kind}"><b>${title}</b>${detail ? `<span>${detail}</span>` : ""}<span>${shape}</span></div></li>`;
  $("nets").innerHTML = NETS.map(([name, idea, layers]) => {
    const square = name === "patches", channels = square ? CHANNELS[t] : 1, side = square ? 9 : LENGTHS[t];
    const out = shapes(layers, channels, side, square);
    const boxes = out.map(l => {
      const extra = [l.s > 1 && l.kind === "conv" ? `stride ${l.s}` : "", l.g > 1 ? "2 groups" : "", l.lrn ? "+ LRN" : "", l.drop ? `dropout ${l.drop}` : ""].filter(Boolean).join(", ");
      const title = l.kind === "conv" ? (square ? `conv ${l.k}×${l.k}` : `conv ${l.k}`) : l.kind === "pool" ? `max pool ${l.k}/${l.s}`
        : l.kind === "inception" ? "inception" : l.kind === "gpool" ? "average" : l.out === 9 ? "9 covers" : "fully connected";
      return box(l.kind, title, extra, l.shape);
    });
    const weights = out.reduce((sum, l) => sum + l.weights, 0);
    const inside = name !== "GoogLeNet" ? "" : `<p class="dim">Inside one inception module, four branches read the same input and their outputs are stacked:</p><div class="branches">` +
      [["conv 1"], ["conv 1", "conv 3"], ["conv 1", "conv 5"], ["max pool 3/1", "conv 1"]].map(b => `<ul class="flow">${b.map(x => box(x.startsWith("conv") ? "conv" : "pool", x, "", "")).join("")}</ul>`).join("") + "</div>";
    return `<div class="net"><h3>${name}</h3><p class="dim">${idea} ${weights.toLocaleString("en-GB")} weights for this input.</p>` +
      `<ol class="flow">${box("input", "input", "", square ? `${channels} × 9 × 9` : `1 × ${side}`)}${boxes.join("")}</ol>${inside}</div>`;
  }).join("");
}
$("input").innerHTML = ["spectrum", "9×9 patch, 4 PCs", "area profiles", "area + moment", "+ spectrum"].map((n, i) => `<option value="${i}">Test ${i + 1}: ${n}</option>`).join("");
$("input").onchange = drawNets;
drawNets();

async function main() {
  const bytes = Uint8Array.from(atob(CUBE), c => c.charCodeAt(0));
  cube = new Uint8Array(await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
  rgb = await pixels(DATA.rgb); gt = channel(await pixels(DATA.gt)); train = await pixels(DATA.train);
  pcs = await Promise.all(DATA.pcs.map(async u => channel(await pixels(u))));
  maps = await Promise.all(DATA.maps.map(row => Promise.all(row.map(async v => channel(await pixels(v.img))))));
  runMaps = await Promise.all(RUNS.runs.map(row => Promise.all(row.map(async v => channel(await pixels(v.img))))));
  trainMask = channel(await pixels(RUNS.train));
  trees = pcs.map(f => [maxTree(f, w, h), maxTree(f.map(v => 255 - v), w, h)]);
  $("pc").innerHTML = DATA.explained.map((v, i) => `<option value="${i}">PC ${i + 1} (${(100 * v).toFixed(1)}% of variance)</option>`).join("");
  $("legend").innerHTML = NAMES.slice(1).map((n, i) => `<span><i style="background:rgb(${pal[i + 1]})"></i>${n}</span>`).join("");
  table(); table2(); drawScene(); drawPixel(); drawFilter(); drawMap(); drawRun();
  $("status").textContent = "";

  for (const id of ["scene", "thick", "orig", "thin"]) $(id).onclick = e => { pixel = at(e, $(id)); drawScene(); drawPixel(); drawFilter(); };
  document.querySelectorAll("[data-view]").forEach(b => b.onclick = () => { view = b.dataset.view; press("view", view); drawScene(); });
  document.querySelectorAll("[data-show]").forEach(b => b.onclick = () => { show = b.dataset.show; press("show", show); drawMap(); });
  $("pc").onchange = $("attr").onchange = $("level").oninput = drawFilter;
  $("grid").onclick = $("grid").onkeydown = e => {
    const d = e.target.closest("td[data-m]");
    if (d && (e.type === "click" || e.key === "Enter")) { sel = [+d.dataset.m, +d.dataset.t]; drawMap(); }
  };
  document.querySelectorAll("[data-show2]").forEach(b => b.onclick = () => { show2 = b.dataset.show2; press("show2", show2); drawRun(); });
  $("grid2").onclick = $("grid2").onkeydown = e => {
    const d = e.target.closest("td[data-m]");
    if (d && (e.type === "click" || e.key === "Enter")) { sel2 = [+d.dataset.m, +d.dataset.t]; drawRun(); }
  };
  $("map2").onmousemove = e => {
    const p = at(e, $("map2")), a = runMaps[sel2[0]][sel2[1]];
    $("readout2").textContent = gt[p] ? `Truth: ${NAMES[gt[p]]} · predicted: ${NAMES[a[p]]}${a[p] === gt[p] ? "" : " ✗"}${trainMask[p] ? " · training pixel" : ""}` : "Unlabelled pixel";
  };
  $("map").onmousemove = e => {
    const p = at(e, $("map")), a = maps[sel[0]][sel[1]];
    $("readout").textContent = gt[p] ? `Truth: ${NAMES[gt[p]]} · predicted: ${NAMES[a[p]]}${a[p] === gt[p] ? "" : " ✗"}` : "Unlabelled pixel";
  };
}
main().catch(e => { $("status").textContent = "The demo could not start: " + e.message; });
