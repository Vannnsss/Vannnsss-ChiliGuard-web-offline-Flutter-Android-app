const state = {
  selectedFile: null,
  selectedSample: null,
  lastResult: null,
  viewMode: "side",
  showingAnnotatedOnly: true,
  camStream: null,
  camTimer: null,
  camBusy: false,
};

const el = (id) => document.getElementById(id);

function showError(msg) {
  el("error-text").textContent = msg;
  el("error-banner").classList.remove("hidden");
}

function hideError() {
  el("error-banner").classList.add("hidden");
}

el("error-close").addEventListener("click", hideError);

// Tab switching
document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const target = btn.dataset.tab;
    document.querySelectorAll(".tab-btn").forEach((b) => {
      b.classList.remove("bg-white", "text-emerald-700", "shadow-sm");
      b.classList.add("text-slate-600");
    });
    btn.classList.add("bg-white", "text-emerald-700", "shadow-sm");
    btn.classList.remove("text-slate-600");

    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.add("hidden"));
    el(`tab-${target}`).classList.remove("hidden");
  });
});

// Threshold sliders
el("conf-slider").addEventListener("input", (e) => {
  el("conf-val").textContent = Number(e.target.value).toFixed(2);
});
el("iou-slider").addEventListener("input", (e) => {
  el("iou-val").textContent = Number(e.target.value).toFixed(2);
});

// File upload & drag-and-drop
function handleSelectedFile(file) {
  if (!file) return;
  hideError();
  state.selectedFile = file;
  state.selectedSample = null;
  el("original-img").src = URL.createObjectURL(file);
  el("detect-btn").disabled = false;
  runPredict();
}

el("file-input").addEventListener("change", (e) => handleSelectedFile(e.target.files[0]));

const dropZone = el("drop-zone");
dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("border-emerald-500", "bg-emerald-50/50");
});
dropZone.addEventListener("dragleave", () => {
  dropZone.classList.remove("border-emerald-500", "bg-emerald-50/50");
});
dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("border-emerald-500", "bg-emerald-50/50");
  if (e.dataTransfer.files.length > 0) {
    handleSelectedFile(e.dataTransfer.files[0]);
  }
});

// View mode controls
function applyViewMode() {
  const origWrap = el("original-img").parentElement;
  const annWrap = el("annotated-wrap");
  if (state.viewMode === "side") {
    origWrap.classList.remove("hidden");
    annWrap.classList.remove("hidden");
  } else {
    origWrap.classList.toggle("hidden", state.showingAnnotatedOnly);
    annWrap.classList.toggle("hidden", !state.showingAnnotatedOnly);
  }
}

el("view-side").addEventListener("click", () => {
  state.viewMode = "side";
  el("view-side").className = "px-2.5 py-1 rounded bg-emerald-50 text-emerald-700 font-medium border border-emerald-200";
  el("view-toggle").className = "px-2.5 py-1 rounded bg-slate-100 text-slate-600 font-medium";
  applyViewMode();
});

el("view-toggle").addEventListener("click", () => {
  if (state.viewMode === "toggle") {
    state.showingAnnotatedOnly = !state.showingAnnotatedOnly;
  } else {
    state.viewMode = "toggle";
    state.showingAnnotatedOnly = true;
  }
  el("view-toggle").className = "px-2.5 py-1 rounded bg-emerald-50 text-emerald-700 font-medium border border-emerald-200";
  el("view-side").className = "px-2.5 py-1 rounded bg-slate-100 text-slate-600 font-medium";
  applyViewMode();
});

el("detect-btn").addEventListener("click", runPredict);

async function runPredict() {
  if (!state.selectedFile && !state.selectedSample) return;
  hideError();
  const btn = el("detect-btn");
  btn.disabled = true;
  btn.textContent = "Memproses...";

  try {
    const form = new FormData();
    if (state.selectedFile) {
      form.append("file", state.selectedFile);
    } else {
      form.append("sample_name", state.selectedSample);
    }
    form.append("conf", el("conf-slider").value);
    form.append("iou", el("iou-slider").value);

    const res = await fetch("/api/predict", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Gagal melakukan deteksi.");

    state.lastResult = data;
    renderResult(data);
  } catch (err) {
    showError(err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Jalankan Deteksi";
  }
}

function statusBadge(status) {
  if (status === "sehat") return "bg-emerald-100 text-emerald-800";
  if (status === "waspada") return "bg-amber-100 text-amber-800";
  return "bg-red-100 text-red-800";
}

function renderResult(data) {
  el("preview-empty").classList.add("hidden");
  el("preview-container").classList.remove("hidden");
  el("export-bar").classList.remove("hidden");
  el("result-details").classList.remove("hidden");

  el("annotated-img").src = data.annotated_image;
  el("meta-total").textContent = data.total_detections;
  el("meta-ms").textContent = data.inference_ms;
  el("meta-res").textContent = `${data.image_width} x ${data.image_height}`;
  applyViewMode();

  const recList = el("recommendations-list");
  if (data.recommendations.length === 0) {
    recList.innerHTML = `<p class="text-sm text-slate-500">Tidak ada objek yang terdeteksi pada threshold saat ini. Coba turunkan nilai Confidence Threshold.</p>`;
  } else {
    recList.innerHTML = data.recommendations
      .map(
        (r) => `
      <div class="border border-slate-200 rounded-lg p-3.5 space-y-1.5">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <div class="font-semibold text-sm text-slate-900">${r.nama_id || r.class_name} <span class="text-xs font-normal text-slate-500">(${r.class_name})</span></div>
          <div class="flex items-center gap-2">
            <span class="px-2 py-0.5 rounded-full text-xs font-medium ${statusBadge(r.status)}">${(r.status || "info").toUpperCase()}</span>
            <span class="text-xs font-mono bg-slate-100 px-2 py-0.5 rounded">${r.count} objek</span>
          </div>
        </div>
        <p class="text-xs text-slate-600">${r.deskripsi || ""}</p>
        <p class="text-xs text-slate-800"><strong>Penanganan:</strong> ${r.penanganan || "-"}</p>
      </div>`
      )
      .join("");
  }

  const tbody = el("detections-tbody");
  if (data.detections.length === 0) {
    tbody.innerHTML = `<tr><td colspan="4" class="py-4 text-center text-slate-400">Tidak ada deteksi</td></tr>`;
  } else {
    tbody.innerHTML = data.detections
      .map(
        (d, idx) => `
      <tr>
        <td class="py-2 px-3 text-slate-500">${idx + 1}</td>
        <td class="py-2 px-3 font-medium text-slate-900">${d.class_name}</td>
        <td class="py-2 px-3 font-mono">${(d.confidence * 100).toFixed(1)}%</td>
        <td class="py-2 px-3 font-mono text-slate-500">[${d.bbox.join(", ")}]</td>
      </tr>`
      )
      .join("");
  }
}

// Export helpers
function triggerDownload(href, filename) {
  const a = document.createElement("a");
  a.href = href;
  a.download = filename;
  a.click();
}

el("dl-img").addEventListener("click", () => {
  if (!state.lastResult) return;
  triggerDownload(state.lastResult.annotated_image, `deteksi-${Date.now()}.jpg`);
});

el("dl-json").addEventListener("click", () => {
  if (!state.lastResult) return;
  const { annotated_image, ...clean } = state.lastResult;
  const blob = new Blob([JSON.stringify(clean, null, 2)], { type: "application/json" });
  triggerDownload(URL.createObjectURL(blob), `laporan-deteksi-${Date.now()}.json`);
});

el("dl-csv").addEventListener("click", () => {
  if (!state.lastResult) return;
  const rows = [["class_id", "class_name", "confidence", "x1", "y1", "x2", "y2"]];
  state.lastResult.detections.forEach((d) => {
    rows.push([d.class_id, d.class_name, d.confidence, ...d.bbox]);
  });
  const csv = rows.map((r) => r.join(",")).join("\n");
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
  triggerDownload(URL.createObjectURL(blob), `laporan-deteksi-${Date.now()}.csv`);
});

// Load samples
async function loadSamples() {
  try {
    const res = await fetch("/api/samples");
    const data = await res.json();
    const container = el("sample-list");
    container.innerHTML = data.samples
      .map(
        (s) => `
      <button type="button" data-sample="${s.name}" data-url="${s.url}" class="sample-btn text-left p-2 rounded-lg border border-slate-200 hover:border-emerald-500 hover:bg-emerald-50/40 truncate transition">
        ${s.label}
      </button>`
      )
      .join("");

    container.querySelectorAll(".sample-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.selectedFile = null;
        state.selectedSample = btn.dataset.sample;
        el("original-img").src = btn.dataset.url;
        el("detect-btn").disabled = false;
        runPredict();
      });
    });
  } catch {
    el("sample-list").innerHTML = `<span class="text-slate-400">Gagal memuat sampel.</span>`;
  }
}

// Load evaluation data
function renderTable(theadId, tbodyId, rows) {
  if (!rows || rows.length === 0) return;
  const cols = Object.keys(rows[0]);
  el(theadId).innerHTML = `<tr>${cols.map((c) => `<th class="py-2 px-3">${c}</th>`).join("")}</tr>`;
  el(tbodyId).innerHTML = rows
    .map((r) => `<tr>${cols.map((c) => `<td class="py-2 px-3">${r[c]}</td>`).join("")}</tr>`)
    .join("");
}

async function loadEvaluation() {
  try {
    const res = await fetch("/api/evaluation");
    const data = await res.json();
    renderTable("eval-thead", "eval-tbody", data.evaluation_summary);
    renderTable("dataset-thead", "dataset-tbody", data.dataset_stats);
    el("eval-charts").innerHTML = data.charts
      .map(
        (c) => `
      <div class="bg-white border border-slate-200 rounded-xl p-4 space-y-2">
        <h3 class="text-sm font-semibold text-slate-900">${c.title}</h3>
        <img src="${c.url}" alt="${c.title}" class="w-full rounded-lg border border-slate-100" />
      </div>`
      )
      .join("");
  } catch {
    // Biarkan kosong jika gagal memuat evaluasi
  }
}

// Webcam logic
function setCamStatus(msg) {
  const box = el("cam-status");
  if (!msg) {
    box.classList.add("hidden");
  } else {
    box.textContent = msg;
    box.classList.remove("hidden");
  }
}

el("cam-start").addEventListener("click", async () => {
  setCamStatus("");
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    setCamStatus("Browser atau koneksi ini tidak mendukung akses kamera (gunakan localhost atau HTTPS).");
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } });
    state.camStream = stream;
    el("cam-video").srcObject = stream;
    el("cam-start").disabled = true;
    el("cam-stop").disabled = false;
    el("cam-snap").disabled = false;
    el("cam-auto").disabled = false;
  } catch (err) {
    setCamStatus(`Gagal mengakses kamera: ${err.message}`);
  }
});

function stopCamera() {
  if (state.camTimer) {
    clearInterval(state.camTimer);
    state.camTimer = null;
  }
  el("cam-auto").checked = false;
  el("cam-auto").disabled = true;
  if (state.camStream) {
    state.camStream.getTracks().forEach((t) => t.stop());
    state.camStream = null;
  }
  el("cam-video").srcObject = null;
  el("cam-start").disabled = false;
  el("cam-stop").disabled = true;
  el("cam-snap").disabled = true;
}

el("cam-stop").addEventListener("click", stopCamera);

async function captureAndDetect() {
  if (!state.camStream || state.camBusy) return;
  const video = el("cam-video");
  if (!video.videoWidth || !video.videoHeight) return;

  state.camBusy = true;
  const canvas = el("cam-canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);

  canvas.toBlob(async (blob) => {
    try {
      const form = new FormData();
      form.append("file", blob, "webcam.jpg");
      form.append("conf", el("conf-slider").value);
      form.append("iou", el("iou-slider").value);

      const res = await fetch("/api/predict", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Deteksi kamera gagal.");

      el("cam-result-img").src = data.annotated_image;
      const summary = Object.entries(data.counts)
        .map(([k, v]) => `${k}: ${v}`)
        .join(" | ");
      el("cam-summary").textContent = `Terdeteksi ${data.total_detections} objek (${data.inference_ms} ms)${summary ? " — " + summary : ""}`;
    } catch (err) {
      setCamStatus(err.message);
    } finally {
      state.camBusy = false;
    }
  }, "image/jpeg", 0.85);
}

el("cam-snap").addEventListener("click", captureAndDetect);

el("cam-auto").addEventListener("change", (e) => {
  if (e.target.checked) {
    captureAndDetect();
    state.camTimer = setInterval(captureAndDetect, 1000);
  } else if (state.camTimer) {
    clearInterval(state.camTimer);
    state.camTimer = null;
  }
});

loadSamples();
loadEvaluation();
