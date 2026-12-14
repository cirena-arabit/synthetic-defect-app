// Synthetic Defect Generator - front end (no build step, plain JS)
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

async function api(path, opts = {}) {
  const r = await fetch(path, opts.body && !(opts.body instanceof FormData)
    ? { ...opts, headers: { "Content-Type": "application/json" }, body: JSON.stringify(opts.body) } : opts);
  if (!r.ok) {
    let msg = r.statusText;
    try { msg = (await r.json()).detail || msg; } catch {}
    throw new Error(msg);
  }
  return r.json();
}

const state = { photos: [], types: [], scenarios: [], filter: "all", runs: [], run: null };

// ---------------------------------------------------------------- tabs
$$("nav button").forEach(b => b.onclick = () => showTab(b.dataset.tab));
function showTab(t) {
  $$("nav button").forEach(b => b.classList.toggle("active", b.dataset.tab === t));
  $$(".tab").forEach(s => s.classList.toggle("active", s.id === "tab-" + t));
  if (t === "runs") loadRuns();
  if (t === "generate") loadCoverage();
}

// ---------------------------------------------------------------- job bar
let lastJobStatus = null;
async function pollJob() {
  let j;
  try { j = await api("/api/job"); } catch { return setTimeout(pollJob, 4000); }
  const bar = $("#jobbar");
  if (j.status === "idle") { bar.classList.add("hidden"); }
  else {
    bar.classList.remove("hidden", "done", "failed");
    if (j.status === "finished") bar.classList.add("done");
    if (j.status === "failed") bar.classList.add("failed");
    $("#jobkind").textContent = j.kind[0].toUpperCase() + j.kind.slice(1);
    $("#jobstatus").textContent = { running: "running…", finished: "finished", failed: "failed: " + (j.error || ""), stopped: "stopped" }[j.status];
    $("#jobcount").textContent = j.total ? `${j.done} / ${j.total}` : "";
    $("#jobprog").style.width = j.total ? (100 * j.done / j.total) + "%" : (j.busy ? "5%" : "100%");
    $("#jobstop").classList.toggle("hidden", !j.busy);
    const log = $("#joblog");
    const atBottom = log.scrollTop + log.clientHeight >= log.scrollHeight - 4;
    log.textContent = j.log.join("\n");
    if (atBottom) log.scrollTop = log.scrollHeight;
  }
  $("#analyzeBtn").disabled = $("#genBtn").disabled = $("#dryBtn").disabled = $("#outlineBtn").disabled = j.busy;
  if (lastJobStatus === "running" && j.status !== "running") onJobDone(j);
  lastJobStatus = j.status;
  setTimeout(pollJob, j.busy ? 1500 : 5000);
}
function onJobDone(j) {
  loadStatus();
  if (j.kind === "analysis") loadPhotos();
  if (j.kind === "generation" && j.result && j.result.out_dir) {
    loadRuns().then(() => { showTab("runs"); openRun(j.result.out_dir.split(/[\\/]/).pop()); });
  }
  if (j.kind === "dry run") $("#joblog").classList.remove("hidden");
}
$("#jobstop").onclick = () => api("/api/job/stop", { method: "POST" });
$("#joblogtoggle").onclick = () => $("#joblog").classList.toggle("hidden");

async function loadStatus() {
  const s = await api("/api/status");
  $("#sys").textContent = `GPU: ${s.gpu} · analysis: ${s.analyzer} (free) · ${s.analyzed}/${s.photos} photos analyzed`;
}

// ---------------------------------------------------------------- photos
async function loadPhotos() {
  state.photos = await api("/api/photos");
  renderPhotos();
  if (editor.file) renderEditor();
}
const activeDefects = p => p.defects.filter(d => !d.removed);
const needsCheck = p => p.analyzed && (
  (p.kind === "defect" && (activeDefects(p).length === 0 || activeDefects(p).some(d => !d.confirmed))) ||
  (p.kind === "clean" && !p.panel_confirmed));
const isReady = p => p.analyzed && !needsCheck(p) && p.kind !== "unusable";

$$("#photoFilter button").forEach(b => b.onclick = () => {
  state.filter = b.dataset.f;
  $$("#photoFilter button").forEach(x => x.classList.toggle("on", x === b));
  renderPhotos();
});

function filteredPhotos() {
  const f = state.filter;
  return state.photos.filter(p => f === "all" || (f === "check" && needsCheck(p)) || (f === "new" && !p.analyzed) ||
    (f === "clean" && p.kind === "clean") || (f === "defect" && p.kind === "defect") ||
    (f === "outline" && p.kind === "defect" && p.defects.some(d => !d.removed &&
      (!d.mask || (d.mask_auto && !(d.review && d.review.verdict === "ok"))))));
}

function renderPhotos() {
  const P = state.photos;
  const list = filteredPhotos();
  $("#photoCounts").textContent = `${P.length} photos · ${P.filter(p => p.analyzed).length} analyzed · ` +
    `${P.filter(isReady).length} ready · ${P.filter(needsCheck).length} need a check · showing ${list.length}`;
  const grid = $("#photoGrid");
  grid.innerHTML = list.map(photoCard).join("") || `<p class="muted">Nothing here.</p>`;
  $$(".card", grid).forEach(el => el.onclick = () => openEditor(el.dataset.file));
}

// overlay drawn in full-resolution photo coordinates; the svg scales with the image
function overlaySvg(p, interactive = false) {
  if (!p.size) return "";
  const [w, h] = p.size, sw = w / 220;
  let s = `<svg viewBox="0 0 ${w} ${h}" preserveAspectRatio="xMidYMid meet" ${interactive ? 'id="edSvg"' : ""}>`;
  if (p.kind !== "unusable" && p.front_face && !p.panel_mask) {
    s += `<polygon points="${p.front_face.map(q => q.join(",")).join(" ")}" fill="#1f8bd622" stroke="#1f8bd6" stroke-width="${sw * 1.4}"/>`;
    if (interactive) p.front_face.forEach((q, i) =>
      s += `<circle class="corner" data-c="${i}" cx="${q[0]}" cy="${q[1]}" r="${w / 70}" fill="#fff" stroke="#1f8bd6" stroke-width="${sw * 1.4}"/>`);
  }
  if (p.kind === "defect") p.defects.forEach((d, k) => {
    if (d.removed) return;
    const [x0, y0, x1, y1] = d.box;
    const col = d.confirmed ? "#2e9d5b" : "#e0392b";
    s += `<rect x="${x0}" y="${y0}" width="${x1 - x0}" height="${y1 - y0}" fill="none" stroke="${col}" stroke-width="${sw}"/>`;
    s += `<circle cx="${x0}" cy="${y0}" r="${w / 50}" fill="${col}"/><text x="${x0}" y="${y0 + w / 140}" font-size="${w / 36}" fill="#fff" text-anchor="middle" font-family="sans-serif" font-weight="bold">${k + 1}</text>`;
  });
  return s + `<rect id="drawRect" class="hidden" fill="#e0392b22" stroke="#e0392b" stroke-width="${sw}" stroke-dasharray="${sw * 3}"/></svg>`;
}

function statusPill(p) {
  if (!p.analyzed) return `<span class="pill">not analyzed yet</span>`;
  if (p.kind === "unusable") return `<span class="pill">not used</span>`;
  if (p.kind === "clean") return p.panel_confirmed ? `<span class="pill ok">✓ panel checked</span>`
    : `<span class="pill warn">check panel outline</span>`;
  const act = activeDefects(p);
  if (!act.length) return `<span class="pill warn">no defect marked</span>`;
  const todo = act.filter(d => !d.confirmed).length;
  return todo ? `<span class="pill warn">${todo} of ${act.length} defect type(s) to confirm</span>`
    : `<span class="pill ok">✓ ${act.map(d => esc(d.type)).join(", ")}</span>`;
}

function photoCard(p) {
  return `<div class="card ${needsCheck(p) ? "flag" : ""}" data-file="${esc(p.file)}" title="Click to check / edit">
    <div class="thumb"><img loading="lazy" src="/api/photo?w=480&file=${encodeURIComponent(p.file)}" alt="">${overlaySvg(p)}</div>
    <div class="meta">
      <div class="top"><span class="name" title="${esc(p.file)}">${esc(p.name)}</span><span class="pill">${esc(p.kind)}</span></div>
      ${statusPill(p)}
      ${p.material && p.kind !== "unusable" ? `<div class="small muted">${p.material_confirmed ? "" : "≈ "}${esc(p.material)}</div>` : ""}
    </div></div>`;
}

// ---------------------------------------------------------------- photo editor
const editor = { file: null, newType: "" };
const send = async body => {
  try { await api("/api/photos/correct", { method: "POST", body: { file: editor.file, ...body } }); await loadPhotos(); }
  catch (e) { alert(e.message); }
};

function openEditor(file) {
  editor.file = file;
  editor.list = filteredPhotos().map(p => p.file);
  $("#editor").classList.remove("hidden");
  renderEditor();
}
function closeEditor() { editor.file = null; $("#editor").classList.add("hidden"); }
function stepEditor(dir) {
  const L = editor.list || [];
  const i = L.indexOf(editor.file);
  if (i < 0 || !L.length) return;
  const j = i + dir;
  if (j < 0 || j >= L.length) return;
  editor.file = L[j];
  renderEditor();
}

function typeSelect(d) {
  const opts = state.types.map(t => `<option value="${esc(t)}" ${d.confirmed && t === d.type ? "selected" : ""}>${esc(t)}</option>`).join("");
  const ph = d.confirmed ? "" : `<option value="" selected disabled>Guess: ${esc(d.type)} (${Math.round(d.confidence * 100)}%) - pick to confirm</option>`;
  return `<select data-act="type">${ph}${opts}</select>`;
}

function renderEditor() {
  const p = state.photos.find(x => x.file === editor.file);
  if (!p) return closeEditor();
  if (shapes.target && shapes.file === p.file) return renderShapeMode(p);
  shapes.target = null;
  const L = editor.list || [], i = L.indexOf(p.file);
  let side = `<div class="edhead"><b>${esc(p.name)}</b><span class="muted small">${esc(p.folder)} · ${i + 1} of ${L.length}</span></div>
    <label>This photo shows</label>
    <select id="edKind">${[["clean", "a clean panel (use as base)"], ["defect", "a defect (use as source)"], ["unusable", "nothing usable (skip)"]]
      .map(([k, t]) => `<option value="${k}" ${k === p.kind ? "selected" : ""}>${t}</option>`).join("")}</select>`;
  if (p.analyzed && p.kind !== "unusable") {
    const col = n => (state.colors || []).find(c => c.name === n);
    const fams = [...new Set((state.colors || []).map(c => c.family))];
    side += `<label>Panel color <span class="muted small">(Bobrick CGL colors guide)</span></label>
      <div class="colrow">${p.material && col(p.material) ? `<img class="sw" src="${col(p.material).swatch}" alt="">` : ""}
      <select id="edMat"><option value="">${p.material_confirmed ? "- clear -" : "choose the color…"}</option>
        ${fams.map(f => `<optgroup label="${esc(f)}">${state.colors.filter(c => c.family === f).map(c =>
          `<option value="${esc(c.name)}" ${p.material_confirmed && c.name === p.material ? "selected" : ""}>${esc(c.name)} (${esc(c.code)})</option>`).join("")}</optgroup>`).join("")}
      </select></div>`;
    if (p.material_confirmed) side += `<p class="small muted">✓ confirmed. Defects only go onto panels of the same color.</p>`;
    else if ((p.material_candidates || []).length) side += `<p class="small muted">Best guesses - click the right one:</p>
      <div class="cands">${p.material_candidates.map(n => col(n) ? `<button class="ghost cand" data-name="${esc(n)}" title="${esc(n)} ${esc(col(n).code)}">
        <img class="sw" src="${col(n).swatch}" alt=""><span>${esc(n)}</span></button>` : "").join("")}</div>`;
  }
  if (!p.analyzed) side += `<p class="muted">Not analyzed yet - run "Analyze new photos" first.</p>`;
  else if (p.kind === "defect") {
    side += `<label>Defects <span class="muted small">(green = confirmed)</span></label>`;
    side += p.defects.map((d, k) => `
      <div class="def ${d.removed ? "removed" : ""}" data-i="${d.index}">
        <span class="n" style="background:${d.removed ? "#999" : d.confirmed ? "#2e9d5b" : "#e0392b"}">${k + 1}</span>
        ${d.removed ? `<span class="muted">removed${d.added ? " (drawn)" : ""}</span>` : typeSelect(d)}
        <button class="ghost" data-act="${d.removed ? "restore" : "remove"}" title="${d.removed ? "Use again" : "Not a defect / wrong box - remove"}">${d.removed ? "undo" : "✕"}</button>
      </div>
      ${d.removed ? "" : `<div class="cut" data-i="${d.index}"><span class="small muted">tracing what will be cut out…</span></div>`}`).join("") || `<p class="muted small">No defect marked yet.</p>`;
    side += `<div class="addbox"><label>Add a missed defect</label>
      <select id="edNewType"><option value="">1. choose its type…</option>${state.types.map(t => `<option ${t === editor.newType ? "selected" : ""}>${esc(t)}</option>`).join("")}</select>
      <p class="small muted">2. then drag a box around it on the photo.</p></div>`;
  }
  side += shapesSection(p);
  if (p.analyzed && p.kind !== "unusable" && !p.panel_mask && p.front_face) side += p.panel_confirmed
    ? `<p class="small muted">✓ blue 4-corner outline checked (a painted panel area replaces it).</p>`
    : `<p class="small muted">Or, if the blue 4-corner outline already fits: <button class="ghost" id="edPanelOk">✓ Outline is right</button></p>`;
  side += `<div class="ednav"><button class="ghost" id="edPrev" ${i <= 0 ? "disabled" : ""}>← Prev</button>
      <button class="ghost" id="edClose">Close</button>
      <button class="ghost" id="edNext" ${i >= L.length - 1 ? "disabled" : ""}>Next →</button></div>
    <p class="small muted">Keys: ← → next/prev · Esc close</p>`;

  $("#edSide").innerHTML = side;
  $("#edPhoto").innerHTML = `<img src="/api/photo?w=1600&file=${encodeURIComponent(p.file)}" alt="">${overlaySvg(p, true)}`;
  wireEditor(p);
}

function svgPoint(svg, e) {
  const pt = svg.createSVGPoint();
  pt.x = e.clientX; pt.y = e.clientY;
  return pt.matrixTransform(svg.getScreenCTM().inverse());
}

// show what will actually be transplanted for each defect (red = traced defect)
async function loadCutouts(p) {
  for (const el of $$("#edSide .cut")) {
    const i = el.dataset.i, file = p.file;
    try {
      const r = await fetch(`/api/cutout?i=${i}&file=${encodeURIComponent(file)}`);
      if (editor.file !== file) return;              // moved on to another photo
      if (!r.ok) { el.innerHTML = ""; continue; }
      const ok = r.headers.get("X-Traced") === "1";
      const why = r.headers.get("X-Reason") || "";
      const url = URL.createObjectURL(await r.blob());
      const d = p.defects.find(x => String(x.index) === String(i));
      el.innerHTML = `<img src="${url}" alt="">` + (ok
        ? `<span class="small muted">Red = what gets transplanted${d && d.mask ? " (your saved outline)" : " (automatic - if it's off, fix it under Shapes)"}.</span>`
        : why.includes("hole")
          ? `<span class="small warnt">Chipping around a hole - skipped automatically. To use it, outline it under Shapes.</span>`
          : `<span class="small warnt">Couldn't trace this defect automatically, so it won't be used. Outline it under Shapes below.</span>`);
    } catch (e) { el.innerHTML = ""; }
  }
}

function wireEditor(p) {
  if (p.kind === "defect") loadCutouts(p);
  wireShapes(p);
  $("#edKind").onchange = e => send({ kind: e.target.value });
  $("#edPrev").onclick = () => stepEditor(-1);
  $("#edNext").onclick = () => stepEditor(1);
  $("#edClose").onclick = closeEditor;
  $$("#edSide .def").forEach(d => {
    const i = +d.dataset.i;
    const sel = $("[data-act=type]", d);
    if (sel) sel.onchange = e => send({ defect_index: i, type: e.target.value });
    const rm = $("[data-act=remove]", d), rs = $("[data-act=restore]", d);
    if (rm) rm.onclick = () => send({ defect_index: i, removed: true });
    if (rs) rs.onclick = () => send({ defect_index: i, removed: false });
  });
  const mat = $("#edMat");
  if (mat) mat.onchange = e => send({ material: e.target.value });
  $$("#edSide .cand").forEach(b => b.onclick = () => send({ material: b.dataset.name }));
  const nt = $("#edNewType");
  if (nt) nt.onchange = e => editor.newType = e.target.value;
  const ok = $("#edPanelOk");
  if (ok) ok.onclick = () => send({ panel_ok: true });
  const pn = $("#edPanelNew");
  if (pn) pn.onclick = () => {
    const [w, h] = p.size, m = 0.1;
    send({ front_face: [[w * m, h * m], [w * (1 - m), h * m], [w * (1 - m), h * (1 - m)], [w * m, h * (1 - m)]] });
  };

  const svg = $("#edSvg");
  if (!svg) return;
  const [W, H] = p.size;
  const clamp = (v, hi) => Math.max(0, Math.min(hi, v));

  // drag panel corners (clean photos)
  $$(".corner", svg).forEach(c => c.onpointerdown = e => {
    e.stopPropagation(); e.preventDefault();
    const k = +c.dataset.c;
    const quad = p.front_face.map(q => [...q]);
    const poly = $("polygon", svg);
    c.setPointerCapture(e.pointerId);
    c.onpointermove = ev => {
      const q = svgPoint(svg, ev);
      quad[k] = [clamp(q.x, W - 1), clamp(q.y, H - 1)];
      c.setAttribute("cx", quad[k][0]); c.setAttribute("cy", quad[k][1]);
      poly.setAttribute("points", quad.map(q => q.join(",")).join(" "));
    };
    c.onpointerup = () => { c.onpointermove = null; send({ front_face: quad }); };
  });

  // draw a new defect box (defect photos)
  if (p.kind !== "defect") return;
  const r = $("#drawRect", svg);
  svg.style.pointerEvents = "auto";
  svg.style.cursor = "crosshair";
  svg.onpointerdown = e => {
    if (!editor.newType) { alert('First choose the type of the missed defect ("Add a missed defect").'); return; }
    e.preventDefault();
    const a = svgPoint(svg, e);
    svg.setPointerCapture(e.pointerId);
    r.classList.remove("hidden");
    let b = a;
    const draw = () => {
      r.setAttribute("x", Math.min(a.x, b.x)); r.setAttribute("y", Math.min(a.y, b.y));
      r.setAttribute("width", Math.abs(b.x - a.x)); r.setAttribute("height", Math.abs(b.y - a.y));
    };
    draw();
    svg.onpointermove = ev => { b = svgPoint(svg, ev); draw(); };
    svg.onpointerup = () => {
      svg.onpointermove = svg.onpointerup = null;
      if (Math.abs(b.x - a.x) < 8 || Math.abs(b.y - a.y) < 8) { r.classList.add("hidden"); return; }
      send({ add_box: [clamp(a.x, W - 1), clamp(a.y, H - 1), clamp(b.x, W - 1), clamp(b.y, H - 1)], type: editor.newType });
    };
  };
}

document.addEventListener("keydown", e => {
  if (!editor.file || shapes.target || ["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName)) return;
  if (e.key === "ArrowRight") stepEditor(1);
  if (e.key === "ArrowLeft") stepEditor(-1);
  if (e.key === "Escape") closeEditor();
});

$("#outlineBtn").onclick = async () => {
  if (!confirm("Outline every defect that has no saved outline yet, using the selection model on this computer (free)?\n\nYour own saved outlines are kept. The new ones are marked 'auto - check'.")) return;
  try { await api("/api/job/outline", { method: "POST" }); pollSoon(); } catch (e) { alert(e.message); }
};
$("#analyzeBtn").onclick = async () => {
  try { await api("/api/job/analyze", { method: "POST" }); pollSoon(); } catch (e) { alert(e.message); }
};
for (const [id, kind] of [["#upClean", "clean"], ["#upDefect", "defect"]]) {
  $(id).onchange = async e => {
    const fd = new FormData();
    fd.append("kind", kind);
    [...e.target.files].forEach(f => fd.append("files", f));
    try {
      const r = await api("/api/photos/upload", { method: "POST", body: fd });
      await loadPhotos(); loadStatus();
      if (r.saved.length && confirm(`${r.saved.length} photo(s) added. Analyze them now?`)) $("#analyzeBtn").click();
    } catch (err) { alert(err.message); }
    e.target.value = "";
  };
}

// ---------------------------------------------------------------- generate
function genFilters() {
  const types = $$("#typeChecks input:checked").map(i => i.value);
  const faces = $$("#faceChecks input:checked").map(i => i.value);
  const ids = $("#scIds").value.split(",").map(s => s.trim()).filter(Boolean);
  return { types, faces, ids };
}
function matchScenarios() {
  const { types, faces, ids } = genFilters();
  return state.scenarios.filter(s => (!types.length || types.includes(s.defect_type)) &&
    (!faces.length || faces.includes(s.face)) &&
    (!ids.length || ids.some(p => s.id === p || s.id.startsWith(p))));
}
function renderScenarios() {
  const m = matchScenarios();
  const count = parseInt($("#count").value);
  const images = m.reduce((a, s) => a + (count || s.quantity), 0);
  $("#scCount").textContent = `${m.length} scenarios · up to ${images} images`;
  $("#scTable tbody").innerHTML = m.slice(0, 400).map(s => `<tr><td>${esc(s.id)}</td><td>${esc(s.defect_type)}</td>
    <td class="wrap">${esc(s.appearance)}</td><td>${esc(s.face)}</td><td>${esc(s.zone)}</td><td>${esc(s.orientation)}</td>
    <td class="wrap">${esc(s.size)}</td><td>${esc(s.cat)}</td><td>${s.quantity}</td></tr>`).join("") +
    (m.length > 400 ? `<tr><td colspan="9" class="muted">… ${m.length - 400} more</td></tr>` : "");
}
function chip(name, value) {
  return `<label><input type="checkbox" value="${esc(value)}">${esc(name)}</label>`;
}
async function loadScenarios() {
  state.scenarios = await api("/api/scenarios");
  const types = [...new Set(state.scenarios.map(s => s.defect_type))];
  const faces = [...new Set(state.scenarios.map(s => s.face))];
  $("#typeChecks").innerHTML = types.map(t => chip(t, t)).join("");
  $("#faceChecks").innerHTML = faces.map(f => chip(f, f)).join("");
  $$("#typeChecks input, #faceChecks input").forEach(i => i.onchange = renderScenarios);
  $("#scIds").oninput = $("#count").oninput = renderScenarios;
  renderScenarios();
}

async function startGenerate(dry) {
  const { types, faces, ids } = genFilters();
  const methods = ["classical"];
  const m = matchScenarios();
  if (!m.length) return alert("No scenarios match.");
  const count = parseInt($("#count").value) || null;
  if (!dry) {
    const n = m.reduce((a, s) => a + (count || s.quantity), 0) * methods.length;
    if (n > 200 && !confirm(`This can make up to ${n} images and take a long time. Continue?`)) return;
  }
  try {
    await api("/api/job/generate", { method: "POST", body: {
      scenarios: ids, types, faces, count, methods, dry_run: dry, placement: $("#placement").value, plan_color: $("#planColor").value } });
    pollSoon();
  } catch (e) { alert(e.message); }
}
async function loadCoverage() {
  const el = $("#coverage");
  if (!el) return;
  try {
    const c = await api("/api/coverage");
    const has = new Set(c.cells.map(x => x.type));
    const types = c.types.filter(t => has.has(t));
    if (!types.length) { el.innerHTML = `<p class="muted small">No confirmed defects yet - confirm them on the Photos tab.</p>`; return; }
    const cell = (t, m) => c.cells.find(x => x.type === t && x.material === m);
    let h = `<table class="cov"><thead><tr><th>Color</th><th title="checked clean panels">Clean panels</th>${types.map(t => `<th>${esc(t)}</th>`).join("")}</tr></thead><tbody>`;
    for (const m of c.materials) {
      const np = c.panels[m] || 0;
      h += `<tr><td>${esc(m)}</td><td class="${np ? "" : "gap"}">${np}</td>` + types.map(t => {
        const x = cell(t, m);
        if (!x) return `<td class="none">-</td>`;
        const ok = np || x.own_panel;
        return `<td class="${ok ? "good" : "gap"}" title="${x.sources} defect(s); ${x.own_panel} with checked outline (own panel); ${np} clean panel(s)">${x.sources}${x.own_panel ? ` <span class="muted">(${x.own_panel} own)</span>` : ""}</td>`;
      }).join("") + `</tr>`;
    }
    el.innerHTML = h + `</tbody></table>
      <p class="small muted">Number = confirmed defects of that type on that color ("own" = can also move on its own panel). "≈" = color not confirmed yet.
      <span class="gapk">Red</span>: no checked clean panel of that color and no own-panel outline, so those defects can't be used yet.
      Fix by photographing clean panels of that color, or checking the outline on the defect photo.</p>`;
  } catch (e) { el.innerHTML = `<p class="muted small">${esc(e.message)}</p>`; }
}
$("#dryBtn").onclick = () => startGenerate(true);
$("#genBtn").onclick = () => startGenerate(false);

// ---------------------------------------------------------------- runs
const fmtRun = n => n.replace(/(\d{4})(\d\d)(\d\d)-(\d\d)(\d\d)(\d\d)/, "$1-$2-$3 $4:$5");
const shortName = f => (f || "").split(/[\\/]/).pop();
const rv = { name: null, rows: [], skipped: [], filter: "all", show: {} };   // run being reviewed

async function loadRuns() {
  state.runs = await api("/api/runs");
  $("#runList").innerHTML = state.runs.map(r => {
    const left = r.to_review ?? (r.images - r.approved - (r.rejected || 0));
    const good = r.passed ?? r.images;
    return `<div class="runitem ${state.run === r.name ? "on" : ""}" data-run="${r.name}">
      <b>${fmtRun(r.name)}</b><br>
      <span class="muted">${good} images · ${r.approved} approved${left > 0 ? ` · <span class="todo">${left} to review</span>` : " · ✓ done"}<br>
      ${esc(r.scenarios.join(", "))}</span></div>`;
  }).join("") || `<p class="muted" style="padding:8px">No runs yet.</p>`;
  $$(".runitem").forEach(el => el.onclick = () => openRun(el.dataset.run));
}

async function openRun(name) {
  state.run = name;
  $$(".runitem").forEach(el => el.classList.toggle("on", el.dataset.run === name));
  const d = await api(`/api/runs/${name}`);
  if (rv.name !== name) { rv.filter = "all"; rv.show = {}; }
  Object.assign(rv, { name, rows: d.rows, skipped: d.skipped });
  renderRun();
}

// images that failed the automatic check (too faint, too small...) are kept apart
const qcOk = r => r.qc === "pass";
const rvMatch = r => rv.filter === "auto" ? !qcOk(r)
  : qcOk(r) && (rv.filter === "all" || (rv.filter === "todo" && !r.review) || r.review === rv.filter);
const rvVisible = () => rv.rows.filter(r => r.file && rvMatch(r));

function renderRun() {
  const R = rv.rows.filter(r => r.file && qcOk(r));
  const n = { all: R.length, todo: R.filter(r => !r.review).length,
    approved: R.filter(r => r.review === "approved").length, rejected: R.filter(r => r.review === "rejected").length,
    auto: rv.rows.filter(r => r.file && !qcOk(r)).length };
  const approvedAll = rv.rows.filter(r => r.file && r.review === "approved").length;
  const groups = {};
  rv.rows.filter(r => (!r.file && rv.filter === "all") || (r.file && rvMatch(r))).forEach(r => (groups[r.scenario_id] ||= []).push(r));
  const reasons = [...new Set(rv.skipped.map(s => s.reason))].join("; ");
  $("#runDetail").innerHTML = `
    <div class="rvhead">
      <div><b>${fmtRun(rv.name)}</b> <span class="muted">· ${n.all} images · ${n.approved} approved · ${n.todo} to review${n.auto ? ` · ${n.auto} failed the auto-check` : ""}</span>
        ${rv.skipped.length ? `<div class="small muted" title="${esc(reasons)}">${rv.skipped.length} scenario(s) couldn't be made: ${esc(reasons)}</div>` : ""}</div>
      <div class="rvact">
        ${n.all ? `<button id="rvStart" class="ghost">${n.todo ? "Review one by one" : "Open full screen"}</button>` : ""}
        <a class="btn ${approvedAll ? "" : "ghost disabled"}" id="rvDl" href="/api/runs/${rv.name}/download">Download approved (${approvedAll})</a>
      </div>
    </div>
    <div class="filters">
      <div class="seg" id="rvFilter">${[["all", "All"], ["todo", "To review"], ["approved", "Approved"], ["rejected", "Rejected"]]
        .concat(n.auto ? [["auto", "Failed auto-check"]] : [])
        .map(([k, t]) => `<button data-f="${k}" class="${rv.filter === k ? "on" : ""}" ${k === "auto" ? 'title="Defects the app judged too faint or too small to see. Not counted; you can still approve one if it looks fine."' : ""}>${t} (${n[k]})</button>`).join("")}</div>
      <span class="small muted">Each card shows the <b>new image</b>; flip to <b>Original</b> to compare. Left = whole panel, right = zoom on the red box.</span>
    </div>
    ${Object.entries(groups).map(([sid, rs]) => `<div class="scgroup"><h4>${esc(sid)}
        <span class="muted">${esc([rs[0].defect_type, rs[0].appearance, rs[0].face, rs[0].zone, rs[0].orientation, rs[0].size].filter(Boolean).join(" · "))}</span></h4>
      ${notMade(rs)}<div class="rgrid">${rs.filter(r => r.file).map(runCard).join("")}</div></div>`).join("")
      || `<p class="muted">Nothing here${rv.filter === "todo" ? " - everything has been reviewed" : ""}.</p>`}`;
  if (rv.filter === "auto") $("#runDetail .filters").insertAdjacentHTML("afterend",
    `<p class="small autonote">These images were set aside automatically: the defect blends into the panel's texture or is too small to see. They aren't in "To review" and aren't downloaded unless you approve them.</p>`);

  $$("#rvFilter button").forEach(b => b.onclick = () => { rv.filter = b.dataset.f; renderRun(); });
  const st = $("#rvStart");
  if (st) st.onclick = () => {
    const L = rvVisible();
    const first = L.find(r => !r.review) || L[0] || rv.rows.find(r => r.file);
    if (first) openViewer(first.file);
  };
  $("#rvDl").onclick = e => { if (!approvedAll) { e.preventDefault(); alert("Approve some images first."); } };
  $$(".rcard").forEach(el => {
    const file = el.dataset.file;
    if (!file) return;
    $$("[data-v]", el).forEach(b => b.onclick = () => vote(file, b.dataset.v));
    $$("[data-show]", el).forEach(b => b.onclick = () => { rv.show[file] = b.dataset.show; updateCard(file); });
    $(".rimg", el).onclick = () => openViewer(file);
  });
}

function notMade(rs) {
  const bad = rs.filter(r => !r.file);
  if (!bad.length) return "";
  const why = [...new Set(bad.map(r => r.qc_reason || r.qc || "failed"))].join("; ");
  return `<div class="small muted notmade">${bad.length} of ${rs.length} couldn't be made (${esc(why)}).</div>`;
}

const shortQc = s => /texture/.test(s) ? "lost in texture" : /small/.test(s) ? "too small" : /faint/.test(s) ? "too faint" : "auto-check failed";

function cardSrc(r) {
  return rv.show[r.file] === "before"
    ? `/api/runs/${rv.name}/before?file=${encodeURIComponent(r.file)}`
    : `/runs/${rv.name}/${esc(r.preview)}`;
}

function runCard(r) {
  const v = r.review, before = rv.show[r.file] === "before";
  return `<div class="rcard ${v}" data-file="${esc(r.file)}">
    <div class="rimg" title="Click to open full screen"><img loading="lazy" src="${cardSrc(r)}" alt="">
      <span class="rtag ${before ? "orig" : ""}">${before ? "Original (before)" : "New image"}</span>
      ${v ? `<span class="rverdict ${v}">${v === "approved" ? "✓ Approved" : "✕ Rejected"}</span>` : ""}</div>
    <div class="rbar">
      <div class="seg mini"><button data-show="after" class="${before ? "" : "on"}">New</button><button data-show="before" class="${before ? "on" : ""}">Original</button></div>
      ${r.qc === "pass" ? "" : `<span class="pill warn" title="${esc(r.qc_reason)}">⚠ ${esc(shortQc(r.qc_reason))}</span>`}
      <span class="vote"><button data-v="approved" class="${v === "approved" ? "yes" : "off"}">✓ Looks real</button><button data-v="rejected" class="${v === "rejected" ? "no" : "off"}">✕ Reject</button></span>
    </div>
    <div class="rsrc small muted" title="clean panel ← defect taken from">${esc(shortName(r.base_photo))} ← ${esc(shortName(r.defect_photo))}</div>
  </div>`;
}

function updateCard(file) {
  const el = $$(".rcard").find(x => x.dataset.file === file);
  const r = rv.rows.find(x => x.file === file);
  if (!el || !r) return;
  const tmp = document.createElement("div");
  tmp.innerHTML = runCard(r);
  const fresh = tmp.firstElementChild;
  el.replaceWith(fresh);
  $$("[data-v]", fresh).forEach(b => b.onclick = () => vote(file, b.dataset.v));
  $$("[data-show]", fresh).forEach(b => b.onclick = () => { rv.show[file] = b.dataset.show; updateCard(file); });
  $(".rimg", fresh).onclick = () => openViewer(file);
}

// toggle: clicking the current verdict again clears it
async function vote(file, verdict, toggle = true) {
  const r = rv.rows.find(x => x.file === file);
  if (!r) return;
  const next = toggle && r.review === verdict ? "" : verdict;
  try { await api(`/api/runs/${rv.name}/review`, { method: "POST", body: { file, verdict: next } }); }
  catch (e) { return alert(e.message); }
  r.review = next;
  if (viewer.open) rvDirty = true;                 // redraw the grid when the reviewer closes
  else { const y = window.scrollY; renderRun(); window.scrollTo(0, y); }
  loadRuns();
}
let rvDirty = false;

// ---------------------------------------------------------------- full-screen reviewer
const viewer = { open: false, list: [], file: null, which: "after", box: true };

function openViewer(file) {
  viewer.list = rvVisible().map(r => r.file);
  if (!viewer.list.includes(file)) viewer.list = rv.rows.filter(r => r.file && qcOk(r)).map(r => r.file);
  viewer.file = file; viewer.which = "after"; viewer.open = true;
  $("#viewer").classList.remove("hidden");
  renderViewer();
}
function closeViewer() {
  viewer.open = false;
  $("#viewer").classList.add("hidden");
  if (rvDirty) { rvDirty = false; const y = window.scrollY; renderRun(); window.scrollTo(0, y); }
}
function stepViewer(dir) {
  const i = viewer.list.indexOf(viewer.file) + dir;
  if (i < 0 || i >= viewer.list.length) return false;
  viewer.file = viewer.list[i]; viewer.which = "after";
  renderViewer();
  return true;
}
function renderViewer() {
  const r = rv.rows.find(x => x.file === viewer.file);
  if (!r) return closeViewer();
  const i = viewer.list.indexOf(r.file), n = viewer.list.length;
  const f = encodeURIComponent(r.file);
  const src = viewer.box ? `/api/runs/${rv.name}/marked?file=${f}&which=${viewer.which}`
    : viewer.which === "after" ? `/runs/${rv.name}/${r.file.replace(/\\/g, "/")}`
    : `/api/photo?file=${encodeURIComponent(r.base_photo)}&w=2400`;
  $("#viewerImg").src = src;
  $("#vPos").textContent = `${i + 1} of ${n}`;
  $("#vCap").textContent = `${r.scenario_id} · ${[r.defect_type, r.zone, r.size].filter(Boolean).join(" · ")}`;
  $("#vTag").textContent = viewer.which === "after" ? "New image" : "Original (before)";
  $("#vTag").classList.toggle("orig", viewer.which === "before");
  $$("#vWhich button").forEach(b => b.classList.toggle("on", b.dataset.w === viewer.which));
  $("#vBox").checked = viewer.box;
  $("#vYes").className = r.review === "approved" ? "yes" : "off";
  $("#vNo").className = r.review === "rejected" ? "no" : "off";
  $("#vPrev").disabled = i <= 0; $("#vNext").disabled = i >= n - 1;
  // warm the cache for the other side so flipping is instant
  const other = viewer.which === "after" ? "before" : "after";
  if (viewer.box) new Image().src = `/api/runs/${rv.name}/marked?file=${f}&which=${other}`;
}
async function viewerVote(verdict) {
  await vote(viewer.file, verdict, false);
  if (!stepViewer(1)) renderViewer();              // move on to the next image
}
const flipViewer = () => { viewer.which = viewer.which === "after" ? "before" : "after"; renderViewer(); };
$$("#vWhich button").forEach(b => b.onclick = () => { viewer.which = b.dataset.w; renderViewer(); });
$("#vBox").onchange = e => { viewer.box = e.target.checked; renderViewer(); };
$("#vYes").onclick = () => viewerVote("approved");
$("#vNo").onclick = () => viewerVote("rejected");
$("#vPrev").onclick = () => stepViewer(-1);
$("#vNext").onclick = () => stepViewer(1);
$("#vClose").onclick = closeViewer;
$("#viewerImg").onclick = flipViewer;
$("#viewer").onclick = e => { if (e.target.id === "viewer" || e.target.classList.contains("vstage")) closeViewer(); };
document.addEventListener("keydown", e => {
  if (!viewer.open) return;
  const k = e.key.toLowerCase();
  if (k === "escape") closeViewer();
  else if (k === "arrowright") stepViewer(1);
  else if (k === "arrowleft") stepViewer(-1);
  else if (k === " " || k === "o") flipViewer();
  else if (k === "b") { viewer.box = !viewer.box; renderViewer(); }
  else if (k === "a") viewerVote("approved");
  else if (k === "r") viewerVote("rejected");
  else return;
  e.preventDefault();
});

let pollTimer = null;
function pollSoon() { lastJobStatus = "running"; }

// ---------------------------------------------------------------- start
(async () => {
  state.types = await api("/api/defect-types");
  state.colors = await api("/api/colors").catch(() => []);
  await Promise.all([loadStatus(), loadPhotos(), loadScenarios()]);
  pollJob();
  const m = location.hash.match(/^#photo=(.+)$/);       // link straight to one photo
  if (m) openEditor(decodeURIComponent(m[1]));
})();
