const SVG_ICONS = {
  checkCircle: `<svg viewBox="0 0 24 24" width="26" height="26" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/></svg>`,
  xCircle: `<svg viewBox="0 0 24 24" width="26" height="26" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="15" y1="9" x2="9" y2="15"/><line x1="9" y1="9" x2="15" y2="15"/></svg>`,
  alertTriangle: `<svg viewBox="0 0 24 24" width="26" height="26" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>`,
  clock: `<svg class="icon-sm" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg>`,
  bolt: `<svg class="icon-sm" viewBox="0 0 24 24" fill="none" stroke="#2563eb" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg>`,
  play: `<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="5 3 19 12 5 21 5 3"/></svg>`,
  stop: `<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="5" y="5" width="14" height="14" rx="2"/></svg>`,
  pause: `<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="6" y="4" width="4" height="16"/><rect x="14" y="4" width="4" height="16"/></svg>`,
};

const state = {
  modelMode: "ensemble",      // ensemble | yolo | compare
  inputMode: "upload",        // upload | camera
  visMode: "original",        // original | edges | contours
  threshold: 60,
  intervalMs: 500,
  currentSource: null,        // { type: "sample", id, filename, url } | { type: "file", file, filename, previewUrl }
  uploadResponse: null,
  cameraResponse: null,
  history: [],
  snapshots: [],
  // Camera runtime state
  stream: null,
  cameraActive: false,
  detectionPaused: false,
  loopTimer: null,
  inFlight: false,
  lastFrameTimestamp: 0,
  waitingFrameTicks: 0,
};

const els = {
  switchBtns: document.querySelectorAll(".switch-btn"),
  tabBtns: document.querySelectorAll(".tab-btn"),
  visBtns: document.querySelectorAll(".vis-btn"),
  visGroup: document.getElementById("vis-toggle-group"),
  camDeviceWrap: document.getElementById("camera-device-wrap"),
  camSelect: document.getElementById("camera-select"),
  uploadPanel: document.getElementById("upload-panel"),
  cameraPanel: document.getElementById("camera-panel"),
  dropZone: document.getElementById("drop-zone"),
  fileInput: document.getElementById("file-input"),
  btnChooseFile: document.getElementById("btn-choose-file"),
  imageMetaBadge: document.getElementById("image-meta-badge"),
  previewPlaceholder: document.getElementById("preview-placeholder"),
  previewImage: document.getElementById("preview-image"),
  uploadLoading: document.getElementById("upload-loading"),
  samplesGrid: document.getElementById("samples-grid"),
  historyList: document.getElementById("history-list"),
  btnClearHistory: document.getElementById("btn-clear-history"),
  systemStatusPill: document.getElementById("system-status-pill"),
  systemStatusText: document.getElementById("system-status-text"),
  // Camera elements
  cameraVideo: document.getElementById("camera-video"),
  captureCanvas: document.getElementById("capture-canvas"),
  cameraIdleMsg: document.getElementById("camera-idle-msg"),
  cameraHudTop: document.getElementById("camera-hud-top"),
  hudPredBadge: document.getElementById("hud-pred-badge"),
  hudPredText: document.getElementById("hud-pred-text"),
  hudFpsBadge: document.getElementById("hud-fps-badge"),
  btnToggleCamera: document.getElementById("btn-toggle-camera"),
  btnSnapshot: document.getElementById("btn-snapshot"),
  btnPauseDetect: document.getElementById("btn-pause-detect"),
  intervalBtns: document.querySelectorAll(".interval-btn"),
  thresholdSlider: document.getElementById("threshold-slider"),
  thresholdValue: document.getElementById("threshold-value"),
  // Results & details
  singleResultCard: document.getElementById("single-result-card"),
  compareResultCard: document.getElementById("compare-result-card"),
  resultHeaderLabel: document.getElementById("result-header-label"),
  latencyChip: document.getElementById("latency-chip"),
  statusBanner: document.getElementById("status-banner"),
  bannerIcon: document.getElementById("banner-icon"),
  bannerLabel: document.getElementById("banner-label"),
  bannerSub: document.getElementById("banner-sub"),
  bannerConfidence: document.getElementById("banner-confidence"),
  probRapiText: document.getElementById("prob-rapi-text"),
  probRapiFill: document.getElementById("prob-rapi-fill"),
  probBerantakanText: document.getElementById("prob-berantakan-text"),
  probBerantakanFill: document.getElementById("prob-berantakan-fill"),
  // Compare
  compareAgreementBanner: document.getElementById("compare-agreement-banner"),
  compareAgreementIcon: document.getElementById("compare-agreement-icon"),
  compareAgreementText: document.getElementById("compare-agreement-text"),
  cmpEnsLatency: document.getElementById("cmp-ens-latency"),
  cmpEnsPill: document.getElementById("cmp-ens-pill"),
  cmpEnsFeat: document.getElementById("cmp-ens-feat"),
  cmpYoloLatency: document.getElementById("cmp-yolo-latency"),
  cmpYoloPill: document.getElementById("cmp-yolo-pill"),
  // Model detail cards
  ensembleDetailCard: document.getElementById("ensemble-detail-card"),
  spatialFeaturesCard: document.getElementById("spatial-features-card"),
  yoloDetailCard: document.getElementById("yolo-detail-card"),
  baseVotesGrid: document.getElementById("base-votes-grid"),
  featNumObjects: document.getElementById("feat-num-objects"),
  featLineAngle: document.getElementById("feat-line-angle"),
  featBaseline: document.getElementById("feat-baseline"),
  featOverlap: document.getElementById("feat-overlap"),
  // Snapshots & Modal
  snapshotCard: document.getElementById("snapshot-card"),
  snapshotCount: document.getElementById("snapshot-count"),
  snapshotList: document.getElementById("snapshot-list"),
  btnInfoModel: document.getElementById("btn-info-model"),
  modelInfoModal: document.getElementById("model-info-modal"),
  btnCloseModal: document.getElementById("btn-close-modal"),
};

function formatStatusLabel(pred, conf) {
  if (conf < state.threshold) {
    return {
      key: "uncertain",
      title: "RAGU-RAGU",
      sub: "Perlu Posisi Kamera / Gambar Lebih Jelas",
      bannerClass: "banner-uncertain",
      hudClass: "hud-uncertain",
      pillClass: "pill-uncertain",
      icon: SVG_ICONS.alertTriangle,
    };
  }
  if (pred === "rapi") {
    return {
      key: "rapi",
      title: "RAPI",
      sub: "",
      bannerClass: "banner-rapi",
      hudClass: "hud-rapi",
      pillClass: "pill-rapi",
      icon: SVG_ICONS.checkCircle,
    };
  }
  return {
    key: "berantakan",
    title: "BERANTAKAN",
    sub: "",
    bannerClass: "banner-berantakan",
    hudClass: "hud-berantakan",
    pillClass: "pill-berantakan",
    icon: SVG_ICONS.xCircle,
  };
}

function syncVisibility() {
  const isUpload = state.inputMode === "upload";
  els.uploadPanel.classList.toggle("hidden", !isUpload);
  els.cameraPanel.classList.toggle("hidden", isUpload);
  els.camDeviceWrap.classList.toggle("hidden", isUpload);

  const showVisToggle = isUpload && (state.modelMode === "ensemble" || state.modelMode === "compare");
  els.visGroup.classList.toggle("hidden", !showVisToggle);

  els.singleResultCard.classList.toggle("hidden", state.modelMode === "compare");
  els.compareResultCard.classList.toggle("hidden", state.modelMode !== "compare");

  els.ensembleDetailCard.classList.toggle("hidden", state.modelMode === "yolo");
  els.spatialFeaturesCard.classList.toggle("hidden", state.modelMode === "yolo");
  els.yoloDetailCard.classList.toggle("hidden", state.modelMode === "ensemble");
}

function resetResultPanel(title = "MENUNGGU INPUT", subText = "") {
  const headerMap = {
    ensemble: "HASIL PREDIKSI · ENSEMBLE (SOFT VOTING)",
    yolo: "HASIL PREDIKSI · YOLOv8n-cls",
    compare: "PERBANDINGAN LANGSUNG · ENSEMBLE VS YOLOv8n-cls",
  };
  els.resultHeaderLabel.textContent = headerMap[state.modelMode] || headerMap.ensemble;
  const iconHtml = state.modelMode === "yolo" ? SVG_ICONS.bolt : SVG_ICONS.clock;
  els.latencyChip.innerHTML = `${iconHtml}<span>-- ms</span>`;

  els.statusBanner.className = "status-banner banner-neutral";
  els.bannerIcon.innerHTML = "";
  els.bannerLabel.textContent = title;
  els.bannerConfidence.textContent = "--%";

  if (subText) {
    els.bannerSub.textContent = subText;
    els.bannerSub.classList.remove("hidden");
  } else {
    els.bannerSub.classList.add("hidden");
  }

  els.probRapiText.textContent = "0.0%";
  els.probRapiFill.style.width = "0%";
  els.probBerantakanText.textContent = "0.0%";
  els.probBerantakanFill.style.width = "0%";

  els.compareAgreementBanner.className = "agreement-banner agree-neutral";
  els.compareAgreementIcon.innerHTML = "";
  els.compareAgreementText.textContent =
    subText || "Pilih gambar atau aktifkan kamera untuk membandingkan kedua model.";
  els.cmpEnsLatency.textContent = "-- ms";
  els.cmpEnsPill.className = "cmp-pill pill-neutral";
  els.cmpEnsPill.textContent = "--";
  els.cmpEnsFeat.textContent = "Sudut: -- · Overlap: --";
  els.cmpYoloLatency.textContent = "-- ms";
  els.cmpYoloPill.className = "cmp-pill pill-neutral";
  els.cmpYoloPill.textContent = "--";

  els.baseVotesGrid.querySelectorAll(".vote-label").forEach((el) => {
    el.className = "vote-label";
    el.textContent = "Menunggu prediksi...";
  });
  els.featNumObjects.textContent = "--";
  els.featLineAngle.textContent = "--";
  els.featBaseline.textContent = "--";
  els.featOverlap.textContent = "--";
}

function updatePreviewDisplay() {
  if (!state.currentSource) return;

  const visMap = state.uploadResponse?.ensemble?.visuals || {};
  let imgSrc = state.currentSource.previewUrl || state.currentSource.url;
  let badgeLabel = state.currentSource.filename || "citra";

  if (state.modelMode !== "yolo" && state.visMode !== "original" && visMap[state.visMode]) {
    imgSrc = visMap[state.visMode];
    const modeTitle = state.visMode === "edges" ? "Overlay Canny & HoughLinesP" : "Overlay Kontur & Baseline";
    badgeLabel = `${modeTitle} · ${badgeLabel}`;
  } else if (visMap.original && state.currentSource.isHeic) {
    imgSrc = visMap.original;
  }

  els.previewPlaceholder.classList.add("hidden");
  els.previewImage.src = imgSrc;
  els.previewImage.classList.remove("hidden");
  els.imageMetaBadge.textContent = badgeLabel;
}

function renderResults(data, sourceMode = state.inputMode) {
  if (sourceMode === "upload") {
    state.uploadResponse = data;
  } else {
    state.cameraResponse = data;
  }

  // Jangan timpa tampilan mode aktif bila response berasal dari mode lain
  if (sourceMode !== state.inputMode) {
    return;
  }

  if (data.preview_url && state.currentSource && state.currentSource.type === "file") {
    state.currentSource.previewUrl = data.preview_url;
  }

  if (state.inputMode === "upload") {
    updatePreviewDisplay();
  }

  if (data.ensemble) {
    renderEnsembleDetails(data.ensemble);
  }

  if (state.modelMode === "compare" && data.ensemble && data.yolo) {
    renderComparisonCard(data);
    return;
  }

  const activeData = state.modelMode === "yolo" ? data.yolo : data.ensemble;
  if (!activeData) return;

  const isYolo = state.modelMode === "yolo";
  els.resultHeaderLabel.textContent = isYolo
    ? "HASIL PREDIKSI · YOLOv8n-cls"
    : "HASIL PREDIKSI · ENSEMBLE (SOFT VOTING)";

  els.latencyChip.innerHTML = `${isYolo ? SVG_ICONS.bolt : SVG_ICONS.clock}<span>${activeData.latency_ms} ms</span>`;

  const statusInfo = formatStatusLabel(activeData.prediction, activeData.confidence);
  els.statusBanner.className = `status-banner ${statusInfo.bannerClass}`;
  els.bannerIcon.innerHTML = statusInfo.icon;
  els.bannerLabel.textContent = statusInfo.title;
  els.bannerConfidence.textContent = `${activeData.confidence.toFixed(1)}%`;

  if (statusInfo.sub) {
    els.bannerSub.textContent = statusInfo.sub;
    els.bannerSub.classList.remove("hidden");
  } else {
    els.bannerSub.classList.add("hidden");
  }

  const rapiPct = activeData.probabilities.rapi ?? 0;
  const messyPct = activeData.probabilities.berantakan ?? 0;
  els.probRapiText.textContent = `${rapiPct.toFixed(1)}%`;
  els.probRapiFill.style.width = `${rapiPct}%`;
  els.probBerantakanText.textContent = `${messyPct.toFixed(1)}%`;
  els.probBerantakanFill.style.width = `${messyPct}%`;

  if (state.inputMode === "camera") {
    els.hudPredBadge.className = `hud-badge ${statusInfo.hudClass}`;
    els.hudPredText.textContent = `LIVE | ${statusInfo.title} · ${activeData.confidence.toFixed(1)}%`;
  }
}

function renderEnsembleDetails(ens) {
  if (ens.base_votes && ens.base_votes.length > 0) {
    els.baseVotesGrid.innerHTML = ens.base_votes
      .map((vote, idx) => {
        const isRapi = vote.prediction === "rapi";
        const cls = isRapi ? "text-rapi" : "text-berantakan";
        const label = isRapi ? "Rapi" : "Berantakan";
        return `
          <div class="mini-card">
            <strong>${idx + 1}. ${vote.name}</strong>
            <span>${vote.spec}</span>
            <em class="${cls}">Prediksi: ${label} (${vote.confidence.toFixed(1)}%)</em>
          </div>
        `;
      })
      .join("");
  }

  if (ens.key_features) {
    const f = ens.key_features;
    els.featNumObjects.textContent = `${f.num_objects} Objek`;
    els.featLineAngle.textContent = `${f.line_angle_std}°`;
    els.featBaseline.textContent = `${f.baseline_std} px`;
    els.featOverlap.textContent = `${f.overlap_ratio}`;
  }
}

function renderComparisonCard(data) {
  const ens = data.ensemble;
  const yolo = data.yolo;
  const ensState = formatStatusLabel(ens.prediction, ens.confidence);
  const yoloState = formatStatusLabel(yolo.prediction, yolo.confidence);

  if (data.agreement) {
    els.compareAgreementBanner.className = "agreement-banner agree-same";
    els.compareAgreementIcon.innerHTML = SVG_ICONS.checkCircle;
    const agreedLabel = ens.prediction.toUpperCase();
    els.compareAgreementText.textContent = `Kedua Model Sepakat: ${agreedLabel} (Selisih keyakinan: ${data.confidence_diff.toFixed(1)}%)`;
  } else {
    els.compareAgreementBanner.className = "agreement-banner agree-diff";
    els.compareAgreementIcon.innerHTML = SVG_ICONS.alertTriangle;
    els.compareAgreementText.textContent = `Hasil Berbeda: Ensemble (${ens.prediction.toUpperCase()}) vs YOLOv8 (${yolo.prediction.toUpperCase()})`;
  }

  els.cmpEnsLatency.textContent = `${ens.latency_ms} ms`;
  els.cmpEnsPill.className = `cmp-pill ${ensState.pillClass}`;
  els.cmpEnsPill.textContent = `${ensState.title} · ${ens.confidence.toFixed(1)}%`;
  els.cmpEnsFeat.textContent = `Sudut: ${ens.key_features.line_angle_std}° · Overlap: ${ens.key_features.overlap_ratio}`;

  els.cmpYoloLatency.textContent = `${yolo.latency_ms} ms`;
  els.cmpYoloPill.className = `cmp-pill ${yoloState.pillClass}`;
  els.cmpYoloPill.textContent = `${yoloState.title} · ${yolo.confidence.toFixed(1)}%`;

  if (state.inputMode === "camera") {
    els.hudPredBadge.className = `hud-badge ${yoloState.hudClass}`;
    els.hudPredText.textContent = `LIVE | YOLO: ${yoloState.title} (${yolo.confidence.toFixed(1)}%) · ENS: ${ensState.title} (${ens.confidence.toFixed(1)}%)`;
  }
}

function pushHistory(filename, data) {
  const active = state.modelMode === "yolo" ? data.yolo : data.ensemble;
  if (!active) return;

  const modelLabel = state.modelMode === "compare" ? "Compare" : state.modelMode === "yolo" ? "YOLOv8" : "Ensemble";
  state.history.unshift({
    filename,
    prediction: active.prediction.toUpperCase(),
    confidence: active.confidence.toFixed(1),
    modelLabel,
  });
  state.history = state.history.slice(0, 6);

  els.historyList.innerHTML = state.history
    .map(
      (item, idx) =>
        `<span class="history-chip mono">${idx + 1}. ${item.filename} → <strong>${item.prediction}</strong> (${item.confidence}% · ${item.modelLabel})</span>`
    )
    .join("");
}

async function runPredictionOnCurrentSource() {
  if (!state.currentSource) return;

  els.uploadLoading.classList.remove("hidden");
  try {
    const form = new FormData();
    form.append("mode", state.modelMode);
    form.append("include_visuals", "true");

    let endpoint = "";
    if (state.currentSource.type === "sample") {
      endpoint = `/api/predict-sample/${state.currentSource.id}`;
    } else {
      endpoint = "/api/predict";
      form.append("file", state.currentSource.file);
      form.append("include_preview", "true");
    }

    const res = await fetch(endpoint, { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Gagal memproses citra.");
    }

    renderResults(data, "upload");
    pushHistory(data.filename || state.currentSource.filename, data);
  } catch (err) {
    alert(err.message || "Terjadi kesalahan saat inferensi.");
  } finally {
    els.uploadLoading.classList.add("hidden");
  }
}

async function loadQuickSamples() {
  try {
    const res = await fetch("/api/samples");
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }
    const { samples } = await res.json();

  els.samplesGrid.innerHTML = samples
    .map((s, idx) => {
      const cls = s.expected === "rapi" ? "sample-rapi" : "sample-berantakan";
      return `
        <button type="button" class="sample-card ${idx === 0 ? "active" : ""}" data-sample-id="${s.id}" data-url="${s.url}" data-filename="${s.filename}">
          <img class="sample-thumb" src="${s.url}" alt="${s.label}">
          <span class="sample-label ${cls}">
            <span class="sample-dot"></span>
            <span>${s.label}</span>
          </span>
        </button>
      `;
    })
    .join("");

  document.querySelectorAll(".sample-card").forEach((card) => {
    card.addEventListener("click", () => {
      document.querySelectorAll(".sample-card").forEach((c) => c.classList.remove("active"));
      card.classList.add("active");
      state.currentSource = {
        type: "sample",
        id: card.dataset.sampleId,
        filename: card.dataset.filename,
        url: card.dataset.url,
      };
      runPredictionOnCurrentSource();
    });
  });

  if (samples.length > 0) {
    state.currentSource = {
      type: "sample",
      id: samples[0].id,
      filename: samples[0].filename,
      url: samples[0].url,
    };
    runPredictionOnCurrentSource();
  }
  } catch (err) {
    console.warn("Gagal memuat sampel cepat:", err);
    els.samplesGrid.innerHTML = `<span class="muted-text">Sampel tidak tersedia (pastikan aplikasi dibuka lewat server FastAPI, mis. http://localhost:8088).</span>`;
  }
}

function handleUploadedFile(file) {
  if (!file) return;
  document.querySelectorAll(".sample-card").forEach((c) => c.classList.remove("active"));
  const lower = file.name.toLowerCase();
  const isHeic = lower.endsWith(".heic") || lower.endsWith(".heif");
  const previewUrl = isHeic ? "" : URL.createObjectURL(file);

  state.currentSource = {
    type: "file",
    file,
    filename: file.name,
    previewUrl,
    isHeic,
  };
  runPredictionOnCurrentSource();
}

// Camera Real-Time Logic
async function populateCameras() {
  if (!navigator.mediaDevices?.enumerateDevices) return;
  const devices = await navigator.mediaDevices.enumerateDevices();
  const cams = devices.filter((d) => d.kind === "videoinput");
  els.camSelect.innerHTML = cams.length
    ? cams
        .map((c, idx) => `<option value="${c.deviceId}">${c.label || `Kamera ${idx + 1}`}</option>`)
        .join("")
    : `<option value="">Kamera Default</option>`;
}

function showCameraDiagnostic(hudText, bannerTitle, bannerSub, isError = false) {
  if (!state.cameraActive) return;

  els.hudPredBadge.className = isError ? "hud-badge hud-berantakan" : "hud-badge hud-uncertain";
  els.hudPredText.textContent = hudText;
  if (isError) {
    els.hudFpsBadge.textContent = "ERR · -- FPS";
    els.systemStatusText.textContent = "Kamera Aktif (Gagal API)";
  }

  if (!state.cameraResponse || isError) {
    els.statusBanner.className = isError ? "status-banner banner-berantakan" : "status-banner banner-uncertain";
    els.bannerIcon.innerHTML = isError ? SVG_ICONS.xCircle : SVG_ICONS.alertTriangle;
    els.bannerLabel.textContent = bannerTitle;
    els.bannerConfidence.textContent = "--%";
    els.bannerSub.textContent = bannerSub;
    els.bannerSub.classList.remove("hidden");

    els.compareAgreementBanner.className = isError ? "agreement-banner agree-diff" : "agreement-banner agree-neutral";
    els.compareAgreementIcon.innerHTML = isError ? SVG_ICONS.xCircle : SVG_ICONS.alertTriangle;
    els.compareAgreementText.textContent = bannerSub;
  }
}

async function startCamera() {
  try {
    const deviceId = els.camSelect.value;
    const constraints = {
      video: deviceId ? { deviceId: { exact: deviceId }, width: { ideal: 960 } } : { facingMode: "environment", width: { ideal: 960 } },
      audio: false,
    };
    state.stream = await navigator.mediaDevices.getUserMedia(constraints);
    els.cameraVideo.srcObject = state.stream;
    els.cameraVideo.classList.remove("hidden");
    try {
      await els.cameraVideo.play();
    } catch (playErr) {
      console.warn("Video play warning:", playErr);
    }

    state.cameraActive = true;
    state.detectionPaused = false;
    state.cameraResponse = null;
    state.waitingFrameTicks = 0;

    await populateCameras();

    els.cameraIdleMsg.classList.add("hidden");
    els.cameraHudTop.classList.remove("hidden");
    els.hudPredBadge.className = "hud-badge hud-uncertain";
    els.hudPredText.textContent = "LIVE | MENUNGGU FRAME...";
    els.hudFpsBadge.textContent = "-- ms · -- FPS";
    resetResultPanel("MENDETEKSI...", "Menunggu frame pertama dari kamera");
    els.btnSnapshot.disabled = false;
    els.btnPauseDetect.disabled = false;
    els.btnPauseDetect.innerHTML = `${SVG_ICONS.pause}<span>Jeda Deteksi</span>`;

    els.btnToggleCamera.className = "btn-danger";
    els.btnToggleCamera.innerHTML = `${SVG_ICONS.stop}<span>Hentikan Kamera</span>`;

    els.systemStatusPill.className = "status-pill status-live";
    els.systemStatusText.textContent = "Kamera Aktif";

    processCameraFrame();
  } catch (err) {
    alert(`Tidak dapat mengakses kamera: ${err.message}`);
  }
}

function stopCamera() {
  if (state.loopTimer) {
    clearTimeout(state.loopTimer);
    state.loopTimer = null;
  }
  if (state.stream) {
    state.stream.getTracks().forEach((t) => t.stop());
    state.stream = null;
  }
  els.cameraVideo.srcObject = null;
  els.cameraVideo.classList.add("hidden");
  state.cameraActive = false;
  state.detectionPaused = false;
  state.inFlight = false;
  state.cameraResponse = null;
  state.waitingFrameTicks = 0;

  els.cameraIdleMsg.classList.remove("hidden");
  els.cameraHudTop.classList.add("hidden");
  els.btnSnapshot.disabled = true;
  els.btnPauseDetect.disabled = true;
  els.btnPauseDetect.innerHTML = `${SVG_ICONS.pause}<span>Jeda Deteksi</span>`;

  els.btnToggleCamera.className = "btn-primary";
  els.btnToggleCamera.innerHTML = `${SVG_ICONS.play}<span>Mulai Kamera</span>`;

  els.systemStatusPill.className = "status-pill status-ready";
  els.systemStatusText.textContent = "Model Siap";

  if (state.inputMode === "camera") {
    resetResultPanel("KAMERA BELUM AKTIF", "Tekan \"Mulai Kamera\" untuk memulai deteksi real-time.");
  }
}

function captureVideoBlob(quality = 0.8) {
  return new Promise((resolve) => {
    const video = els.cameraVideo;
    const w = video.videoWidth;
    const h = video.videoHeight;
    if (!w || !h || video.readyState < 2) {
      resolve(null);
      return;
    }
    els.captureCanvas.width = w;
    els.captureCanvas.height = h;
    const ctx = els.captureCanvas.getContext("2d");
    ctx.drawImage(video, 0, 0, w, h);
    els.captureCanvas.toBlob((blob) => resolve(blob), "image/jpeg", quality);
  });
}

async function processCameraFrame() {
  if (!state.cameraActive || state.detectionPaused || state.inFlight) return;
  if (
    els.cameraVideo.readyState < 2 ||
    !els.cameraVideo.videoWidth ||
    !els.cameraVideo.videoHeight
  ) {
    state.waitingFrameTicks += 1;
    if (state.waitingFrameTicks >= 6) {
      showCameraDiagnostic(
        "LIVE | KAMERA BELUM SIAP",
        "MENUNGGU STREAM VIDEO",
        "Kamera aktif tetapi belum mengirim frame video. Coba pilih kamera lain atau muat ulang halaman.",
        false
      );
    }
    scheduleCameraLoop();
    return;
  }

  state.waitingFrameTicks = 0;
  state.inFlight = true;
  const started = performance.now();
  try {
    const blob = await captureVideoBlob(0.75);
    if (!blob) {
      showCameraDiagnostic(
        "LIVE | GAGAL AMBIL FRAME",
        "FRAME TIDAK TERBACA",
        "Gagal mengambil gambar dari stream video kamera.",
        true
      );
      return;
    }

    const form = new FormData();
    form.append("file", blob, "frame.jpg");
    form.append("mode", state.modelMode);
    form.append("include_visuals", "false");
    form.append("include_preview", "false");

    const res = await fetch("/api/predict", { method: "POST", body: form });
    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const errBody = await res.json();
        if (errBody?.detail) detail = errBody.detail;
      } catch (_) {
        // Response bukan JSON (mis. 404 dari Live Server static)
      }
      const msg =
        res.status === 404
          ? "Endpoint /api/predict tidak ditemukan (404). Pastikan aplikasi dibuka lewat server FastAPI (mis. http://localhost:8088), bukan Live Server (:5500)."
          : `Gagal memproses frame (${detail}).`;
      showCameraDiagnostic("LIVE | API ERROR", "GAGAL DETEKSI", msg, true);
      return;
    }

    if (state.cameraActive) {
      const data = await res.json();
      if (state.cameraActive) {
        renderResults(data, "camera");
      }

      const elapsed = performance.now() - started;
      const fps = Math.min(30, Math.max(1, Math.round(1000 / Math.max(elapsed, state.intervalMs))));
      const activeLatency = state.modelMode === "yolo"
        ? data.yolo?.latency_ms
        : state.modelMode === "ensemble"
        ? data.ensemble?.latency_ms
        : Math.round((data.ensemble?.latency_ms || 0) + (data.yolo?.latency_ms || 0));

      els.hudFpsBadge.textContent = `${activeLatency} ms · ${fps} FPS`;
      els.systemStatusText.textContent = `Kamera Aktif (${fps} FPS)`;
    }
  } catch (err) {
    console.warn("Real-time frame error:", err);
    showCameraDiagnostic(
      "LIVE | KONEKSI GAGAL",
      "SERVER TIDAK TERJANGKAU",
      `Tidak dapat terhubung ke server inferensi (${err.message}). Pastikan backend FastAPI berjalan.`,
      true
    );
  } finally {
    state.inFlight = false;
    scheduleCameraLoop();
  }
}

function scheduleCameraLoop() {
  if (!state.cameraActive || state.detectionPaused) return;
  if (state.loopTimer) clearTimeout(state.loopTimer);
  state.loopTimer = setTimeout(processCameraFrame, state.intervalMs);
}

async function takeSnapshot() {
  if (!state.cameraActive) return;
  const blob = await captureVideoBlob(0.92);
  if (!blob) return;

  const snapName = `snapshot_${new Date().toTimeString().slice(0, 8).replaceAll(":", "")}.jpg`;
  const file = new File([blob], snapName, { type: "image/jpeg" });
  const previewUrl = URL.createObjectURL(blob);

  const form = new FormData();
  form.append("file", file);
  form.append("mode", state.modelMode);
  form.append("include_visuals", "true");

  const res = await fetch("/api/predict", { method: "POST", body: form });
  if (!res.ok) return;
  const data = await res.json();

  const active = state.modelMode === "yolo" ? data.yolo : data.ensemble;
  const statusInfo = formatStatusLabel(active.prediction, active.confidence);

  state.snapshots.unshift({
    name: snapName,
    url: previewUrl,
    label: statusInfo.title,
    conf: active.confidence.toFixed(1),
    model: state.modelMode === "yolo" ? "YOLOv8" : state.modelMode === "ensemble" ? "Ensemble" : "Compare",
    cls: statusInfo.key === "rapi" ? "text-rapi" : statusInfo.key === "berantakan" ? "text-berantakan" : "text-muted",
  });
  state.snapshots = state.snapshots.slice(0, 6);

  els.snapshotCard.classList.remove("hidden");
  els.snapshotCount.textContent = `${state.snapshots.length}`;
  els.snapshotList.innerHTML = state.snapshots
    .map(
      (s) => `
      <div class="snapshot-item">
        <img src="${s.url}" alt="${s.name}">
        <strong class="mono">${s.name}</strong>
        <span class="${s.cls}">${s.label} · ${s.conf}% (${s.model})</span>
      </div>
    `
    )
    .join("");

  renderResults(data, "camera");
  pushHistory(snapName, data);
}

// Event Listeners
els.switchBtns.forEach((btn) => {
  btn.addEventListener("click", () => {
    els.switchBtns.forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.modelMode = btn.dataset.model;
    syncVisibility();

    if (state.inputMode === "upload" && state.currentSource) {
      runPredictionOnCurrentSource();
    } else if (state.inputMode === "camera" && !state.cameraActive) {
      resetResultPanel("KAMERA BELUM AKTIF", "Tekan \"Mulai Kamera\" untuk memulai deteksi real-time.");
    } else if (state.inputMode === "camera" && state.cameraActive) {
      if (!state.detectionPaused) {
        processCameraFrame();
      } else if (state.cameraResponse) {
        renderResults(state.cameraResponse, "camera");
      }
    }
  });
});

els.tabBtns.forEach((btn) => {
  btn.addEventListener("click", () => {
    els.tabBtns.forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.inputMode = btn.dataset.input;
    syncVisibility();

    if (state.inputMode === "upload") {
      if (state.cameraActive) {
        stopCamera();
      }
      if (state.uploadResponse && state.uploadResponse.mode === state.modelMode) {
        renderResults(state.uploadResponse, "upload");
      } else if (state.currentSource) {
        runPredictionOnCurrentSource();
      } else {
        resetResultPanel("MENUNGGU INPUT", "Unggah foto atau pilih sampel uji cepat.");
      }
    } else {
      if (!state.cameraActive) {
        els.cameraVideo.classList.add("hidden");
        els.cameraIdleMsg.classList.remove("hidden");
        els.cameraHudTop.classList.add("hidden");
        resetResultPanel("KAMERA BELUM AKTIF", "Tekan \"Mulai Kamera\" untuk memulai deteksi real-time.");
      } else if (state.cameraResponse) {
        renderResults(state.cameraResponse, "camera");
      }
    }
  });
});

els.visBtns.forEach((btn) => {
  btn.addEventListener("click", () => {
    els.visBtns.forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.visMode = btn.dataset.vis;
    updatePreviewDisplay();
  });
});

els.btnChooseFile.addEventListener("click", (e) => {
  e.stopPropagation();
  els.fileInput.click();
});

els.dropZone.addEventListener("click", () => {
  els.fileInput.click();
});

els.fileInput.addEventListener("change", (e) => {
  if (e.target.files?.[0]) {
    handleUploadedFile(e.target.files[0]);
  }
});

els.dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  els.dropZone.classList.add("drag-over");
});

els.dropZone.addEventListener("dragleave", () => {
  els.dropZone.classList.remove("drag-over");
});

els.dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  els.dropZone.classList.remove("drag-over");
  if (e.dataTransfer.files?.[0]) {
    handleUploadedFile(e.dataTransfer.files[0]);
  }
});

els.btnClearHistory.addEventListener("click", () => {
  state.history = [];
  els.historyList.innerHTML = `<span class="muted-text">Belum ada pengujian di sesi ini.</span>`;
});

els.btnToggleCamera.addEventListener("click", () => {
  if (state.cameraActive) {
    stopCamera();
  } else {
    startCamera();
  }
});

els.camSelect.addEventListener("change", () => {
  if (state.cameraActive) {
    stopCamera();
    startCamera();
  }
});

els.btnPauseDetect.addEventListener("click", () => {
  state.detectionPaused = !state.detectionPaused;
  if (state.detectionPaused) {
    if (state.loopTimer) clearTimeout(state.loopTimer);
    els.btnPauseDetect.innerHTML = `${SVG_ICONS.play}<span>Lanjutkan Deteksi</span>`;
  } else {
    els.btnPauseDetect.innerHTML = `${SVG_ICONS.pause}<span>Jeda Deteksi</span>`;
    scheduleCameraLoop();
  }
});

els.btnSnapshot.addEventListener("click", takeSnapshot);

els.intervalBtns.forEach((btn) => {
  btn.addEventListener("click", () => {
    els.intervalBtns.forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.intervalMs = Number(btn.dataset.ms);
  });
});

els.thresholdSlider.addEventListener("input", () => {
  state.threshold = Number(els.thresholdSlider.value);
  els.thresholdValue.textContent = `${state.threshold}%`;
  if (state.inputMode === "upload" && state.uploadResponse) {
    renderResults(state.uploadResponse, "upload");
  } else if (state.inputMode === "camera" && state.cameraActive && state.cameraResponse) {
    renderResults(state.cameraResponse, "camera");
  }
});

els.btnInfoModel.addEventListener("click", () => {
  els.modelInfoModal.classList.remove("hidden");
});

els.btnCloseModal.addEventListener("click", () => {
  els.modelInfoModal.classList.add("hidden");
});

els.modelInfoModal.addEventListener("click", (e) => {
  if (e.target === els.modelInfoModal) {
    els.modelInfoModal.classList.add("hidden");
  }
});

// Init
syncVisibility();
loadQuickSamples();
