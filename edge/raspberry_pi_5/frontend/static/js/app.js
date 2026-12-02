const $ = (s) => document.querySelector(s);
const state = { file: null, previewUrl: null, lastResult: null };

function setMessage(text, kind = "muted") {
  const el = $("#message");
  el.textContent = text;
  el.className = `message ${kind}`;
}
function setStatus(status, error) {
  const dot = $("#statusDot"), label = $("#statusText");
  dot.className = status === "ready" ? "ready" : status === "error" ? "error" : "";
  label.textContent = status === "ready" ? "All models ready · CPU" :
    status === "error" ? "Model loading error" : "Loading ONNX models…";
  if (error) setMessage(error, "error");
}
async function pollHealth() {
  try {
    const data = await (await fetch("/api/health")).json();
    setStatus(data.models, data.models === "error" ? data.error : null);
    if (data.models === "loading") setTimeout(pollHealth, 2500);
  } catch (_) {
    $("#statusText").textContent = "Server unavailable";
    setTimeout(pollHealth, 4000);
  }
}
function selectFile(file) {
  if (!file) return;
  const allowed = ["image/jpeg", "image/png", "image/webp"];
  if (!allowed.includes(file.type)) return setMessage("Choose a JPG, PNG or WEBP image.", "error");
  if (file.size > 16 * 1024 * 1024) return setMessage("Image exceeds the 16 MB upload limit.", "error");
  state.file = file;
  if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
  state.previewUrl = URL.createObjectURL(file);
  $("#preview").src = state.previewUrl;
  $("#previewWrap").classList.remove("hidden");
  $("#fileName").textContent = `${file.name} · ${(file.size / 1024 / 1024).toFixed(2)} MB`;
  $("#analyzeBtn").disabled = false;
  setMessage("Image ready for analysis.");
}
function renderBars(target, counts) {
  target.replaceChildren();
  const entries = Object.entries(counts || {});
  if (!entries.length) { target.textContent = "No class statistics available."; return; }
  const max = Math.max(1, ...entries.map(([, n]) => Number(n)));
  for (const [name, count] of entries) {
    const row = document.createElement("div"); row.className = "bar-row";
    const label = document.createElement("span"); label.textContent = name;
    const track = document.createElement("div"); track.className = "bar-track";
    const fill = document.createElement("div"); fill.className = "bar-fill";
    fill.style.width = `${Number(count) / max * 100}%`; track.append(fill);
    const value = document.createElement("span"); value.className = "bar-count"; value.textContent = count;
    row.append(label, track, value); target.append(row);
  }
}
function renderDetections(items) {
  const body = $("#detectionsBody"); body.replaceChildren();
  if (!items || !items.length) {
    const tr = document.createElement("tr"), td = document.createElement("td");
    td.colSpan = 4; td.className = "muted"; td.textContent = "No beans were detected in this image.";
    tr.append(td); body.append(tr); return;
  }
  for (const d of items) {
    const tr = document.createElement("tr");
    const values = [d.id, d.predicted_class, `${(d.score * 100).toFixed(1)}%`, d.detector_label];
    values.forEach((value) => { const td = document.createElement("td"); td.textContent = value; if (d.low_confidence) td.className = "low"; tr.append(td); });
    body.append(tr);
  }
}
function showResult(data) {
  state.lastResult = data;
  $("#emptyState").classList.add("hidden");
  $("#resultContent").classList.remove("hidden");
  $("#annotated").src = data.annotated_image;
  $("#beanCount").textContent = data.summary.beans_detected;
  $("#duration").textContent = `${Math.round(data.inference.duration_ms)} ms`;
  const q = data.quality_assessment || {};
  $("#goodPct").textContent = q.available ? `${q.good_percentage}%` : "—";
  $("#qualityCategory").textContent = q.quality_category || "Unable to assess";
  $("#qualityScore").textContent = q.available ? `${q.quality_score}/100` : "—";
  $("#qualityNote").textContent = q.available
    ? (q.recommendations || []).join(" ") + " Experimental score only; not an official grade."
    : (q.message || "Assessment unavailable.");
  renderBars($("#classBars"), data.class_counts);
  renderDetections(data.detections);
}
async function analyze() {
  if (!state.file) return;
  $("#analyzeBtn").disabled = true;
  setMessage("Running segmentation and classification. First inference may take longer…");
  const form = new FormData(); form.append("image", state.file);
  try {
    const response = await fetch("/api/predict", { method: "POST", body: form });
    const data = await response.json();
    if (!response.ok || !data.success) throw new Error(data.error || "Prediction failed.");
    showResult(data);
    setMessage(`Completed: ${data.summary.beans_detected} beans · ${data.inference.duration_ms.toFixed(0)} ms.`);
  } catch (err) {
    setMessage(err.message || "Request failed. Check the server terminal.", "error");
  } finally {
    $("#analyzeBtn").disabled = !state.file;
  }
}
function clearImage() {
  state.file = null;
  if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
  state.previewUrl = null;
  $("#fileInput").value = "";
  $("#previewWrap").classList.add("hidden");
  $("#analyzeBtn").disabled = true;
  setMessage("Select an image to begin.");
}
async function loadSession() {
  const s = await (await fetch("/api/session/summary")).json();
  $("#sessionImages").textContent = s.images;
  $("#sessionBeans").textContent = s.beans;
  $("#sessionFailed").textContent = s.failed;
  $("#sessionAverage").textContent = s.average_inference_ms == null ? "—" : `${Math.round(s.average_inference_ms)} ms`;
  renderBars($("#sessionBars"), s.class_counts);
}
async function loadModels() {
  const m = await (await fetch("/api/models")).json();
  const target = $("#modelInfo"); target.replaceChildren();
  const pairs = [
    ["Segmentation", m.segmentation], ["Feature extractor", m.feature_extractor],
    ["Classifier", m.classifier_architecture], ["Execution provider", m.device],
    ["Class order", (m.classes || []).join(" · ")],
    ["Reported MLP accuracy", `${((m.reported_metrics?.accuracy || 0) * 100).toFixed(2)}%`],
    ["Reported macro F1", m.reported_metrics?.macro_f1 ?? "—"],
    ["Model status", m.status],
  ];
  for (const [key, value] of pairs) {
    const box = document.createElement("div"); box.className = "model-item";
    const label = document.createElement("span"); label.textContent = key.toUpperCase();
    const val = document.createElement("strong"); val.textContent = value ?? "—";
    box.append(label, val); target.append(box);
  }
}
document.querySelectorAll(".tab").forEach((tab) => tab.addEventListener("click", () => {
  document.querySelectorAll(".tab,.view").forEach((el) => el.classList.remove("active"));
  tab.classList.add("active"); $(`#${tab.dataset.view}`).classList.add("active");
  if (tab.dataset.view === "analytics") loadSession().catch(console.error);
  if (tab.dataset.view === "models") loadModels().catch(console.error);
}));
$("#fileInput").addEventListener("change", (e) => selectFile(e.target.files[0]));
$("#dropZone").addEventListener("dragover", (e) => { e.preventDefault(); $("#dropZone").classList.add("drag"); });
$("#dropZone").addEventListener("dragleave", () => $("#dropZone").classList.remove("drag"));
$("#dropZone").addEventListener("drop", (e) => {
  e.preventDefault(); $("#dropZone").classList.remove("drag"); selectFile(e.dataTransfer.files[0]);
});
$("#analyzeBtn").addEventListener("click", analyze);
$("#clearBtn").addEventListener("click", clearImage);
$("#resetSession").addEventListener("click", async () => {
  await fetch("/api/session/reset", { method: "POST" }); await loadSession();
});
pollHealth();
