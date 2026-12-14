// Click-to-select shapes in the photo editor: the panel area and each defect's outline.
// The selection model (Segment Anything, on this computer's GPU) draws a shape from clicks;
// the brush / eraser fix the details. Saved shapes are what the generator uses.

const shapes = {
  file: null, target: null,          // target: "panel" or "d<index>"
  W: 0, H: 0, s: 1,                  // working size of the mask, photo px -> mask px
  mask: null, points: [], undo: [],
  tool: "select", brush: 10, dirty: false, busy: false, msg: "",
};
const SHAPE_COLORS = { panel: [31, 139, 214], defect: [224, 57, 43] };

function shapeName(p, t) {
  if (t === "panel") return "Panel area";
  const d = p.defects.find(x => `d${x.index}` === t);
  const k = p.defects.indexOf(d) + 1;
  return d ? `Defect ${k} outline (${d.type})` : t;
}

// list of shapes in the side panel (normal editor mode)
function shapesSection(p) {
  if (!p.analyzed || p.kind === "unusable") return "";
  const items = [["panel", p.panel_mask ? "saved" : ""]];
  if (p.kind === "defect") p.defects.forEach(d => { if (!d.removed) items.push([`d${d.index}`,
    d.mask ? (d.mask_auto ? (d.review ? d.review.verdict : "auto") : "saved") : "", d.review]); });
  const pill = (t, st, rv) => st === "saved" ? `<span class="pill ok">✓ saved</span>`
    : st === "ok" ? `<span class="pill okish" title="Checked by Claude from a contact sheet">auto - looks right</span>`
    : st === "fix" ? `<span class="pill bad">needs fix</span>`
    : st === "check" || st === "auto" ? `<span class="pill warn">auto - check</span>`
    : `<span class="pill">${t === "panel" ? "not set" : "not outlined"}</span>`;
  return `<label>Shapes <span class="muted small">(click-to-select)</span></label>
    <p class="small muted">${p.kind === "clean"
      ? "Paint the usable panel surface; defects are only placed inside it."
      : "Outline each defect exactly - this is what gets moved. For a chip around a drill hole, include the chip; the hole itself is left behind automatically."}</p>
    <div class="shapelist">${items.map(([t, st, rv]) => `<button class="ghost shapebtn" data-shape="${t}">
      <span>${esc(shapeName(p, t))}</span>${pill(t, st, rv)}</button>
      ${rv && rv.note ? `<div class="small rvnote ${rv.verdict}">${esc(rv.note)}</div>` : ""}`).join("")}</div>`;
}

function wireShapes(p) {
  $$("#edSide [data-shape]").forEach(b => b.onclick = () => startShape(p, b.dataset.shape));
}

async function startShape(p, target) {
  const [w, h] = p.size;
  const s = Math.min(1, 1600 / Math.max(w, h));
  Object.assign(shapes, { file: p.file, target, s, W: Math.round(w * s), H: Math.round(h * s),
    points: [], undo: [], tool: target === "panel" ? "select" : "brush", dirty: false, busy: false, msg: "" });
  shapes.mask = new Uint8Array(shapes.W * shapes.H);
  renderEditor();
  const r = await fetch(`/api/mask?file=${encodeURIComponent(p.file)}&target=${target}`);
  if (r.ok) {
    shapes.mask = await pngToMask(await r.blob());
    const d = p.defects.find(x => `d${x.index}` === target);
    shapes.msg = d && d.mask_auto
      ? (d.review && d.review.note ? `Claude's note: ${d.review.note}. ` : "Outline drawn by the model - check it. ")
        + "Brush / Erase to fix, then Save (marks it as checked)."
      : "Saved shape loaded. Brush / Erase to adjust, or Click-select to redo it with the model.";
    drawShape();
  } else if (target !== "panel") {
    segmentNow(p);                      // first guess from the defect's box
  } else {
    shapes.msg = "Click on the panel surface. Shift+click to remove a wrong part.";
    updateShapeMsg();
  }
}

function endShape() { shapes.target = null; shapes.file = null; renderEditor(); }

async function pngToMask(blob) {
  const bmp = await createImageBitmap(blob);
  const c = new OffscreenCanvas(shapes.W, shapes.H), g = c.getContext("2d");
  g.drawImage(bmp, 0, 0, shapes.W, shapes.H);
  const d = g.getImageData(0, 0, shapes.W, shapes.H).data, m = new Uint8Array(shapes.W * shapes.H);
  for (let i = 0; i < m.length; i++) m[i] = d[i * 4] > 127 ? 1 : 0;
  return m;
}

function pushUndo() {
  shapes.undo.push({ mask: shapes.mask.slice(), points: shapes.points.map(q => [...q]) });
  if (shapes.undo.length > 25) shapes.undo.shift();
  shapes.dirty = true;
}

async function segmentNow(p) {
  if (shapes.busy) return;
  const d = p.defects.find(x => `d${x.index}` === shapes.target);
  const body = { file: p.file, points: shapes.points.map(([x, y, l]) => [x / shapes.s, y / shapes.s, l]) };
  if (d) body.box = d.box;
  shapes.busy = true;
  const st = await api("/api/segment/status").catch(() => ({ loaded: true }));
  shapes.msg = st.loaded ? "Selecting…" : "Loading the selection model (about 30 s the first time)…";
  updateShapeMsg();
  try {
    const r = await fetch("/api/segment", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
    const m = await pngToMask(await r.blob());
    if (shapes.target) {
      shapes.mask = m; shapes.dirty = true;
      shapes.msg = "Click to add, Shift+click to remove. Then brush the fine edges if needed, and Save.";
    }
  } catch (e) { shapes.msg = "Selection failed: " + e.message; }
  shapes.busy = false;
  drawShape(); updateShapeMsg();
}

// ---------------------------------------------------------------- shape mode UI
function renderShapeMode(p) {
  const panel = shapes.target === "panel";
  $("#edSide").innerHTML = `<div class="edhead"><b>${esc(shapeName(p, shapes.target))}</b><span class="muted small">${esc(p.name)}</span></div>
    <div class="tools">${[["select", "🖱 Click-select"], ["brush", "🖌 Brush"], ["erase", "⌫ Erase"]].map(([t, n]) =>
      `<button class="${shapes.tool === t ? "" : "ghost"}" data-tool="${t}">${n}</button>`).join("")}</div>
    <label>Brush size <input type="range" id="shBrush" min="2" max="80" value="${shapes.brush}"></label>
    <p class="small" id="shMsg"></p>
    <div class="row wrap">
      <button class="ghost" id="shUndo" title="Ctrl+Z">↶ Undo</button>
      <button class="ghost" id="shClear">Clear</button>
      ${panel ? `<button class="ghost" id="shAll">Whole photo is panel</button>` : `<button class="ghost" id="shAuto">Redo from box</button>`}
    </div>
    <ul class="small muted tips">
      <li><b>Click-select</b>: click the ${panel ? "panel surface" : "defect"}; click more spots to add, <b>Shift+click</b> to remove (e.g. ${panel ? "a hole, hand or background" : "the hole in the middle of a chip"}).</li>
      <li>Clicking re-runs the model, so do the clicks first and the brush last.</li>
    </ul>
    <div class="row">
      <button id="shSave">✓ Save shape</button>
      <button class="ghost" id="shCancel">Cancel</button>
    </div>
    ${(panel ? p.panel_mask : p.defects.find(x => `d${x.index}` === shapes.target)?.mask)
      ? `<button class="ghost small" id="shDelete">Delete saved shape (go back to automatic)</button>` : ""}`;
  $("#edPhoto").innerHTML = `<img src="/api/photo?w=1600&file=${encodeURIComponent(p.file)}" alt="">
    <canvas id="shapeCv" width="${shapes.W}" height="${shapes.H}" class="${shapes.tool}"></canvas>`;
  wireShapeMode(p);
  drawShape(); updateShapeMsg();
}

function updateShapeMsg() { const el = $("#shMsg"); if (el) el.textContent = shapes.msg; }

let shapeRaf = 0;
function drawShape() {
  if (shapeRaf) return;
  shapeRaf = requestAnimationFrame(() => {
    shapeRaf = 0;
    const cv = $("#shapeCv");
    if (!cv || !shapes.mask) return;
    const g = cv.getContext("2d"), img = g.createImageData(shapes.W, shapes.H), d = img.data;
    const [r, gr, b] = shapes.target === "panel" ? SHAPE_COLORS.panel : SHAPE_COLORS.defect;
    const m = shapes.mask, W = shapes.W;
    for (let i = 0; i < m.length; i++) {
      if (!m[i]) continue;
      // edge pixels stronger, so thin shapes stay visible
      const edge = !m[i - 1] || !m[i + 1] || !m[i - W] || !m[i + W];
      d[i * 4] = r; d[i * 4 + 1] = gr; d[i * 4 + 2] = b; d[i * 4 + 3] = edge ? 255 : 95;
    }
    g.putImageData(img, 0, 0);
    const rad = Math.max(4, shapes.W / 180);
    shapes.points.forEach(([x, y, l]) => {
      g.beginPath(); g.arc(x, y, rad, 0, 7);
      g.fillStyle = l ? "#2e9d5b" : "#e0392b"; g.fill();
      g.lineWidth = rad / 3; g.strokeStyle = "#fff"; g.stroke();
    });
  });
}

function canvasPoint(cv, e) {
  const r = cv.getBoundingClientRect();
  const fit = Math.min(r.width / shapes.W, r.height / shapes.H);
  const ox = (r.width - shapes.W * fit) / 2, oy = (r.height - shapes.H * fit) / 2;
  return [(e.clientX - r.left - ox) / fit, (e.clientY - r.top - oy) / fit, fit];
}

function paint(x, y, val) {
  const R = shapes.brush, W = shapes.W, H = shapes.H, m = shapes.mask;
  for (let yy = Math.max(0, Math.floor(y - R)); yy <= Math.min(H - 1, Math.ceil(y + R)); yy++)
    for (let xx = Math.max(0, Math.floor(x - R)); xx <= Math.min(W - 1, Math.ceil(x + R)); xx++)
      if ((xx - x) ** 2 + (yy - y) ** 2 <= R * R) m[yy * W + xx] = val;
}

function wireShapeMode(p) {
  const cv = $("#shapeCv");
  $$("#edSide [data-tool]").forEach(b => b.onclick = () => { shapes.tool = b.dataset.tool; renderShapeMode(p); });
  $("#shBrush").oninput = e => shapes.brush = +e.target.value;
  $("#shUndo").onclick = () => shapeUndo();
  $("#shClear").onclick = () => { pushUndo(); shapes.mask.fill(0); shapes.points = []; drawShape(); };
  const all = $("#shAll");
  if (all) all.onclick = () => { pushUndo(); shapes.mask.fill(1); shapes.points = []; drawShape(); };
  const auto = $("#shAuto");
  if (auto) auto.onclick = () => { pushUndo(); shapes.points = []; segmentNow(p); };
  $("#shCancel").onclick = () => { if (!shapes.dirty || confirm("Discard the changes to this shape?")) endShape(); };
  $("#shSave").onclick = () => saveShape(p);
  const del = $("#shDelete");
  if (del) del.onclick = async () => {
    if (!confirm("Delete the saved shape? The automatic one will be used again.")) return;
    await api("/api/mask", { method: "POST", body: { file: p.file, target: shapes.target, png: null } });
    shapes.target = null; await loadPhotos();
  };

  cv.onpointerdown = e => {
    e.preventDefault();
    const [x, y] = canvasPoint(cv, e);
    if (x < 0 || y < 0 || x >= shapes.W || y >= shapes.H) return;
    if (shapes.tool === "select") {
      if (shapes.busy) return;
      pushUndo();
      shapes.points.push([x, y, e.shiftKey ? 0 : 1]);
      drawShape(); segmentNow(p);
      return;
    }
    pushUndo();
    const val = shapes.tool === "brush" ? 1 : 0;
    let last = [x, y];
    paint(x, y, val); drawShape();
    cv.setPointerCapture(e.pointerId);
    cv.onpointermove = ev => {
      const [nx, ny] = canvasPoint(cv, ev);
      const n = Math.max(1, Math.ceil(Math.hypot(nx - last[0], ny - last[1]) / Math.max(1, shapes.brush / 2)));
      for (let k = 1; k <= n; k++) paint(last[0] + (nx - last[0]) * k / n, last[1] + (ny - last[1]) * k / n, val);
      last = [nx, ny]; drawShape();
    };
    cv.onpointerup = () => { cv.onpointermove = null; };
  };
}

function shapeUndo() {
  const u = shapes.undo.pop();
  if (!u) return;
  shapes.mask = u.mask; shapes.points = u.points; drawShape();
}

async function saveShape(p) {
  if (!shapes.mask.some(v => v)) return alert("The shape is empty - click on the " + (shapes.target === "panel" ? "panel" : "defect") + " first.");
  const c = new OffscreenCanvas(shapes.W, shapes.H), g = c.getContext("2d");
  const img = g.createImageData(shapes.W, shapes.H), d = img.data;
  for (let i = 0; i < shapes.mask.length; i++) { const v = shapes.mask[i] ? 255 : 0; d[i * 4] = d[i * 4 + 1] = d[i * 4 + 2] = v; d[i * 4 + 3] = 255; }
  g.putImageData(img, 0, 0);
  const blob = await c.convertToBlob({ type: "image/png" });
  const png = await new Promise(res => { const fr = new FileReader(); fr.onload = () => res(fr.result); fr.readAsDataURL(blob); });
  try {
    await api("/api/mask", { method: "POST", body: { file: p.file, target: shapes.target, png } });
    shapes.target = null; shapes.file = null;
    await loadPhotos();
  } catch (e) { alert(e.message); }
}

document.addEventListener("keydown", e => {
  if (!shapes.target) return;
  if (e.key === "Escape") { e.stopImmediatePropagation(); $("#shCancel")?.click(); }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") { e.preventDefault(); shapeUndo(); }
}, true);
