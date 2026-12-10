const SVG_ICONS = {
  checkCircle: `<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/></svg>`,
  xCircle: `<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="15" y1="9" x2="9" y2="15"/><line x1="9" y1="9" x2="15" y2="15"/></svg>`,
  alertTriangle: `<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>`,
  clock: `<svg class="icon-sm" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg>`,
  bolt: `<svg class="icon-sm" viewBox="0 0 24 24" fill="none" stroke="#2563eb" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg>`,
  play: `<svg class="icon-sm" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="5 3 19 12 5 21 5 3"/></svg>`,
  stop: `<svg class="icon-sm" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="5" y="5" width="14" height="14" rx="2"/></svg>`,
  pause: `<svg class="icon-sm" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="6" y="4" width="4" height="16"/><rect x="14" y="4" width="4" height="16"/></svg>`,
};

const state = {
  modelMode: "ensemble",      // ensemble | yolo | compare
  inputMode: "upload",        // upload | camera | esp32
  visMode: "original",        // original | edges | contours
  threshold: 60,
  intervalMs: 500,
  currentSource: null,        // { type: "sample", id, filename, url } | { type: "file", file, filename, previewUrl }
  uploadResponse: null,
  cameraResponse: null,
  esp32Response: null,
  history: [],
  snapshots: [],
  // Camera runtime state
  stream: null,
  cameraActive: false,
  cameraBackend: false,
  backendDeviceIndex: null,
  detectionPaused: false,
  loopTimer: null,
  inFlight: false,
  waitingFrameTicks: 0,
  cameraSmoothWindow: [],
  // ESP32-CAM runtime state
  esp32PreviewUrl: null,
  esp32InFlight: false,
  esp32LedState: "off",
  esp32WatchActive: false,
  esp32WatchPhase: "idle",   // idle | person_present | cooldown
  esp32WatchTimer: null,
  esp32PersonLeftAt: null,
  esp32LastAction: null,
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
  esp32Panel: document.getElementById("esp32-panel"),
  thresholdCard: document.getElementById("threshold-card"),
  esp32UrlInput: document.getElementById("esp32-url"),
  btnEsp32Discover: document.getElementById("btn-esp32-discover"),
  btnEsp32Status: document.getElementById("btn-esp32-status"),
  esp32StatusBadge: document.getElementById("esp32-status-badge"),
  esp32Preview: document.getElementById("esp32-preview"),
  esp32IdleMsg: document.getElementById("esp32-idle-msg"),
  esp32HudTop: document.getElementById("esp32-hud-top"),
  esp32HudBadge: document.getElementById("esp32-hud-badge"),
  esp32HudText: document.getElementById("esp32-hud-text"),
  esp32HudLatency: document.getElementById("esp32-hud-latency"),
  esp32Loading: document.getElementById("esp32-loading"),
  esp32WatchBanner: document.getElementById("esp32-watch-banner"),
  esp32WatchPill: document.getElementById("esp32-watch-pill"),
  esp32WatchSubmeta: document.getElementById("esp32-watch-submeta"),
  esp32WatchMessage: document.getElementById("esp32-watch-message"),
  btnEsp32Watch: document.getElementById("btn-esp32-watch"),
  btnEsp32Capture: document.getElementById("btn-esp32-capture"),
  btnEsp32Led: document.getElementById("btn-esp32-led"),
  esp32AutoLed: document.getElementById("esp32-auto-led"),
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
  cameraBackendStream: document.getElementById("camera-backend-stream"),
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
  compareActionBanner: document.getElementById("compare-action-banner"),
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
  btnBenchCircle: document.getElementById("btn-bench-circle"),
  navBenchmarkBtn: document.getElementById("nav-benchmark-btn"),
  navCompareBtn: document.getElementById("nav-compare-btn"),
  btnOpenBenchInline: document.getElementById("btn-open-bench-inline"),
  modelInfoModal: document.getElementById("model-info-modal"),
  btnCloseModal: document.getElementById("btn-close-modal"),
  // Norix UI telemetry hooks
  contextTitle: document.getElementById("context-title"),
  contextSubtitle: document.getElementById("context-subtitle"),
  stageCardTitle: document.getElementById("stage-card-title"),
  uploadHudRight: document.getElementById("upload-hud-right"),
  ctxStatusDot: document.getElementById("ctx-status-dot"),
  ctxLatencyValue: document.getElementById("ctx-latency-value"),
  verdictRingArc: document.getElementById("verdict-ring-arc"),
  verdictModelTag: document.getElementById("verdict-model-tag"),
  psdSpectrumBars: document.getElementById("psd-spectrum-bars"),
  yoloBenchmarkCard: document.getElementById("yolo-benchmark-card"),
  healthBigScore: document.getElementById("health-big-score"),
  healthDeltaPill: document.getElementById("health-delta-pill"),
  healthBarRight: document.getElementById("health-bar-right"),
  yoloThresholdMirror: document.getElementById("yolo-threshold-mirror"),
  yoloLiveLatency: document.getElementById("yolo-live-latency"),
  aiInsightDot: document.getElementById("ai-insight-dot"),
  aiInsightTag: document.getElementById("ai-insight-tag"),
  aiInsightText: document.getElementById("ai-insight-text"),
  aiInsightBars: document.getElementById("ai-insight-bars"),
};

const GAUGE_CIRCUMFERENCE = 301.59;
const MINI_RING_CIRCUMFERENCE = 94.25;

function setEngineStatus(variant, text) {
  els.systemStatusPill.className = `engine-circle ${variant === "live" ? "status-live" : "status-ready"}`;
  els.ctxStatusDot.className = `inline-dot ${variant === "live" ? "dot-live" : "dot-ready"}`;
  els.systemStatusText.textContent = text;
}

function updateVerdictRing(confidencePct, statusKey) {
  if (!els.verdictRingArc) return;
  const pct = Math.max(0, Math.min(100, Number(confidencePct) || 0));
  const offset = GAUGE_CIRCUMFERENCE * (1 - pct / 100);
  els.verdictRingArc.style.strokeDashoffset = offset.toFixed(2);
  els.verdictRingArc.className = `gauge-arc arc-${statusKey || "rapi"}`;
}

function renderSpectrumBars(features = null, statusKey = "rapi") {
  if (!els.psdSpectrumBars) return;
  const baseHeights = [42, 68, 34, 58, 76, 44, 64, 32, 72, 50, 88, 56, 38, 66, 48, 82, 36, 62, 85, 46, 64, 30, 54, 42];
  const angleFactor = features ? Math.min(1.25, Math.max(0.55, 1 - (Number(features.line_angle_std) || 8) / 60)) : 0.9;
  const objFactor = features ? Math.min(1.2, Math.max(0.7, (Number(features.num_objects) || 6) / 6)) : 1;

  els.psdSpectrumBars.innerHTML = baseHeights
    .map((h, i) => {
      const mod = i % 2 === 0 ? angleFactor : objFactor;
      const pct = Math.min(96, Math.max(22, Math.round(h * mod)));
      const cls = i === 10 || i === 18 ? "spec-bar peak" : i % 3 === 1 ? "spec-bar mid" : "spec-bar";
      return `<span class="${cls}" style="height:${pct}%"></span>`;
    })
    .join("");

  if (els.uploadHudRight && features) {
    els.uploadHudRight.textContent = `${features.num_objects} Objek · Sudut ${features.line_angle_std}°`;
  } else if (els.uploadHudRight && statusKey) {
    els.uploadHudRight.textContent = "448×448 Letterbox";
  }
}

function renderInsightSpark(tone = "ok", confidence = 90) {
  if (!els.aiInsightBars) return;
  const pattern = [42, 64, 52, 78, 58, 88, 70, 84, 96, 76, 60, 92];
  const scale = Math.max(0.45, Math.min(1, Number(confidence || 80) / 100));
  els.aiInsightBars.innerHTML = pattern
    .map((h, idx) => {
      const val = Math.max(24, Math.round(h * scale));
      const barCls =
        tone === "err"
          ? idx >= 7
            ? "spark-col err"
            : "spark-col"
          : idx === 11
          ? "spark-col ok"
          : idx >= 7
          ? "spark-col strong"
          : "spark-col";
      return `<span class="${barCls}" style="height:${val}%"></span>`;
    })
    .join("");
}

function updateInsightCard(statusInfo, activeData, isYolo, ensData) {
  if (!els.aiInsightText || !els.aiInsightTag || !els.aiInsightDot) return;
  const statusParent = els.aiInsightTag.parentElement;
  if (statusInfo.key === "rapi") {
    els.aiInsightDot.className = "inline-dot dot-ready";
    statusParent.className = "insight-status";
    els.aiInsightTag.textContent = "Susunan Sejajar";
    els.aiInsightText.textContent = isYolo
      ? `YOLOv8n-cls memastikan rak rapi dengan keyakinan ${activeData.confidence.toFixed(1)}% (${activeData.latency_ms} ms).`
      : `Estimasi Soft Voting sepakat RAPI (${activeData.confidence.toFixed(1)}%) dengan variasi sudut ${ensData?.key_features?.line_angle_std ?? "--"}°.`;
    renderInsightSpark("ok", activeData.confidence);
  } else if (statusInfo.key === "berantakan") {
    els.aiInsightDot.className = "inline-dot dot-live";
    statusParent.className = "insight-status is-messy";
    els.aiInsightTag.textContent = "Berantakan Terdeteksi";
    els.aiInsightText.textContent =
      state.inputMode === "esp32" || (state.inputMode === "camera" && els.esp32AutoLed?.checked)
        ? `Keyakinan ${activeData.confidence.toFixed(1)}% di bawah standar kerapian; auto-LED ESP32 siap diaktifkan.`
        : `Susunan tidak sejajar atau tumpang tindih terdeteksi (${activeData.confidence.toFixed(1)}%).`;
    renderInsightSpark("err", activeData.confidence);
  } else {
    els.aiInsightDot.className = "inline-dot dot-warn";
    statusParent.className = "insight-status is-warn";
    els.aiInsightTag.textContent = "Perlu Posisi Ulang";
    els.aiInsightText.textContent = `Keyakinan ${activeData.confidence.toFixed(1)}% berada di bawah ambang ${state.threshold}%. Atur jarak atau pencahayaan kamera.`;
    renderInsightSpark("ok", activeData.confidence);
  }
}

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
      sub: "Terima kasih, sandal/sepatu sudah tertata rapi.",
      bannerClass: "banner-rapi",
      hudClass: "hud-rapi",
      pillClass: "pill-rapi",
      icon: SVG_ICONS.checkCircle,
    };
  }
  return {
    key: "berantakan",
    title: "BERANTAKAN",
    sub: "Tolong rapikan kembali sandal/sepatu Anda!",
    bannerClass: "banner-berantakan",
    hudClass: "hud-berantakan",
    pillClass: "pill-berantakan",
    icon: SVG_ICONS.xCircle,
  };
}

function syncVisibility() {
  const isUpload = state.inputMode === "upload";
  const isCamera = state.inputMode === "camera";
  const isEsp32 = state.inputMode === "esp32";
  els.uploadPanel.classList.toggle("hidden", !isUpload);
  els.cameraPanel.classList.toggle("hidden", !isCamera);
  els.esp32Panel.classList.toggle("hidden", !isEsp32);
  els.camDeviceWrap.classList.toggle("hidden", !isCamera);
  els.btnChooseFile.classList.toggle("hidden", !isUpload);
  els.thresholdCard.classList.remove("hidden");

  const showVisToggle = (isUpload || isEsp32) && (state.modelMode === "ensemble" || state.modelMode === "compare");
  els.visGroup.classList.toggle("hidden", !showVisToggle);

  els.singleResultCard.classList.toggle("hidden", state.modelMode === "compare");
  els.compareResultCard.classList.toggle("hidden", state.modelMode !== "compare");

  els.ensembleDetailCard.classList.toggle("hidden", state.modelMode === "yolo");
  els.spatialFeaturesCard.classList.toggle("hidden", state.modelMode === "yolo");
  els.yoloDetailCard.classList.toggle("hidden", state.modelMode === "ensemble");
  if (els.yoloBenchmarkCard) {
    els.yoloBenchmarkCard.classList.toggle("hidden", state.modelMode !== "yolo");
  }

  if (els.navCompareBtn) {
    els.navCompareBtn.classList.toggle("active", state.modelMode === "compare");
  }
  if (els.contextTitle && els.contextSubtitle && els.stageCardTitle) {
    if (isCamera) {
      els.contextTitle.textContent = "SoleSight Live Stream";
      els.contextSubtitle.textContent = "Deteksi kerapian real-time via webcam, HP/virtual cam, atau Kinect Xbox 360.";
      els.stageCardTitle.textContent = "Kamera Real-Time";
    } else if (isEsp32) {
      els.contextTitle.textContent = "ESP32-CAM Inspection";
      els.contextSubtitle.textContent = "Pemantauan otomatis ShoeSense-CAM dan kontrol indikator LED jarak jauh.";
      els.stageCardTitle.textContent = "ESP32-CAM & Visualisasi Citra";
    } else {
      els.contextTitle.textContent = "SoleSight Inspection";
      els.contextSubtitle.textContent = "Pantau kerapian rak sandal & sepatu secara real-time.";
      els.stageCardTitle.textContent = "Kanvas Inspeksi Rak";
    }
  }
}

function resetResultPanel(title = "MENUNGGU", subText = "") {
  const headerMap = {
    ensemble: "Verdict · Ensemble",
    yolo: "Verdict · YOLOv8n-cls",
    compare: "Perbandingan Langsung",
  };
  els.resultHeaderLabel.textContent = headerMap[state.modelMode] || headerMap.ensemble;
  if (els.verdictModelTag) {
    els.verdictModelTag.textContent = state.modelMode === "yolo" ? "YOLOv8n" : "Ensemble";
  }
  const iconHtml = state.modelMode === "yolo" ? SVG_ICONS.bolt : SVG_ICONS.clock;
  els.latencyChip.innerHTML = `${iconHtml}<span>-- ms</span>`;
  if (els.ctxLatencyValue) els.ctxLatencyValue.textContent = "-- ms";

  els.statusBanner.className = "status-banner banner-neutral";
  els.bannerIcon.innerHTML = "";
  els.bannerLabel.textContent = title;
  els.bannerConfidence.textContent = "--%";
  updateVerdictRing(0, "rapi");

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

  if (els.healthBigScore) els.healthBigScore.textContent = "--%";
  if (els.healthBarRight) els.healthBarRight.textContent = "--%";
  if (els.healthDeltaPill) els.healthDeltaPill.textContent = `Target ${state.threshold}%`;

  els.compareAgreementBanner.className = "agreement-banner agree-neutral";
  els.compareAgreementIcon.innerHTML = "";
  els.compareAgreementText.textContent =
    subText || "Pilih gambar atau ambil foto ESP32-CAM untuk membandingkan kedua model.";
  els.compareActionBanner.className = "compare-action-banner hidden";
  els.compareActionBanner.textContent = "";
  els.cmpEnsLatency.textContent = "-- ms";
  els.cmpEnsPill.className = "cmp-pill pill-neutral";
  els.cmpEnsPill.textContent = "--";
  els.cmpEnsFeat.textContent = "Sudut: -- · Overlap: --";
  els.cmpYoloLatency.textContent = "-- ms";
  els.cmpYoloPill.className = "cmp-pill pill-neutral";
  els.cmpYoloPill.textContent = "--";

  els.baseVotesGrid.querySelectorAll(".tile-val").forEach((el) => {
    el.textContent = "--%";
  });
  els.baseVotesGrid.querySelectorAll(".mini-ring-fg").forEach((el) => {
    el.style.strokeDashoffset = MINI_RING_CIRCUMFERENCE;
    el.setAttribute("class", "mini-ring-fg");
  });
  els.featNumObjects.textContent = "--";
  els.featLineAngle.textContent = "--";
  els.featBaseline.textContent = "--";
  els.featOverlap.textContent = "--";
  renderSpectrumBars(null, "rapi");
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

function updateEsp32PreviewDisplay() {
  if (!state.esp32PreviewUrl) return;
  const visMap = state.esp32Response?.ensemble?.visuals || {};
  let imgSrc = state.esp32PreviewUrl;

  if (state.modelMode !== "yolo" && state.visMode !== "original" && visMap[state.visMode]) {
    imgSrc = visMap[state.visMode];
  }

  els.esp32IdleMsg.classList.add("hidden");
  els.esp32Preview.src = imgSrc;
  els.esp32Preview.classList.remove("hidden");
  els.esp32HudTop.classList.remove("hidden");
}

function renderResults(data, sourceMode = state.inputMode) {
  if (sourceMode === "upload") {
    state.uploadResponse = data;
  } else if (sourceMode === "esp32") {
    state.esp32Response = data;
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
  if (data.preview_url && sourceMode === "esp32") {
    state.esp32PreviewUrl = data.preview_url;
  }

  if (state.inputMode === "upload") {
    updatePreviewDisplay();
  } else if (state.inputMode === "esp32") {
    updateEsp32PreviewDisplay();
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
  els.resultHeaderLabel.textContent = isYolo ? "Verdict · YOLOv8n-cls" : "Verdict · Ensemble";
  if (els.verdictModelTag) {
    els.verdictModelTag.textContent = isYolo ? "YOLOv8n" : "Ensemble";
  }

  els.latencyChip.innerHTML = `${isYolo ? SVG_ICONS.bolt : SVG_ICONS.clock}<span>${activeData.latency_ms} ms</span>`;
  if (els.ctxLatencyValue) {
    els.ctxLatencyValue.textContent = `${activeData.latency_ms} ms`;
  }
  if (isYolo && els.yoloLiveLatency) {
    els.yoloLiveLatency.textContent = `~${activeData.latency_ms} ms`;
  }

  const statusInfo = formatStatusLabel(activeData.prediction, activeData.confidence);
  els.statusBanner.className = `status-banner ${statusInfo.bannerClass}`;
  els.bannerIcon.innerHTML = statusInfo.icon;
  els.bannerLabel.textContent = statusInfo.title;
  els.bannerConfidence.textContent = `${activeData.confidence.toFixed(1)}%`;
  updateVerdictRing(activeData.confidence, statusInfo.key);

  if (els.healthBigScore && data.ensemble) {
    const ensConf = data.ensemble.confidence ?? activeData.confidence;
    const diff = ensConf - state.threshold;
    els.healthBigScore.textContent = `${ensConf.toFixed(1)}%`;
    if (els.healthBarRight) els.healthBarRight.textContent = `${ensConf.toFixed(1)}%`;
    if (els.healthDeltaPill) {
      els.healthDeltaPill.textContent = `${diff >= 0 ? "+" : ""}${diff.toFixed(1)} pts vs ambang`;
    }
  }
  updateInsightCard(statusInfo, activeData, isYolo, data.ensemble);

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
  } else if (state.inputMode === "esp32") {
    els.esp32HudBadge.className = `hud-badge ${statusInfo.hudClass}`;
    els.esp32HudText.textContent = `ESP32 | ${statusInfo.title} · ${activeData.confidence.toFixed(1)}%`;
    els.esp32HudLatency.textContent = `${activeData.latency_ms} ms`;
  }
}

function renderEnsembleDetails(ens) {
  if (ens.base_votes && ens.base_votes.length > 0) {
    els.baseVotesGrid.innerHTML = ens.base_votes
      .map((vote, idx) => {
        const isRapi = vote.prediction === "rapi";
        const ringCls = isRapi ? "mini-ring-fg ring-green" : "mini-ring-fg ring-red";
        const pct = Math.max(0, Math.min(100, Number(vote.confidence) || 0));
        const offset = (MINI_RING_CIRCUMFERENCE * (1 - pct / 100)).toFixed(2);
        return `
          <div class="mini-ring-tile" title="${escapeHtml(vote.spec || "")}">
            <div>
              <span class="tile-label">${idx + 1}. ${escapeHtml(vote.name)}</span>
              <strong class="tile-val mono">${pct.toFixed(1)}%</strong>
            </div>
            <svg class="mini-ring-svg" viewBox="0 0 40 40" aria-hidden="true">
              <circle class="mini-ring-bg" cx="20" cy="20" r="15"></circle>
              <circle class="${ringCls}" cx="20" cy="20" r="15" stroke-dasharray="${MINI_RING_CIRCUMFERENCE}" stroke-dashoffset="${offset}"></circle>
            </svg>
          </div>
        `;
      })
      .join("");
  }

  if (ens.key_features) {
    const f = ens.key_features;
    els.featNumObjects.textContent = `${f.num_objects}`;
    els.featLineAngle.textContent = `${f.line_angle_std}°`;
    els.featBaseline.textContent = `${f.baseline_std} px`;
    els.featOverlap.textContent = `${f.overlap_ratio}`;
    renderSpectrumBars(f, ens.prediction);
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
  } else if (state.inputMode === "esp32") {
    els.esp32HudBadge.className = `hud-badge ${yoloState.hudClass}`;
    els.esp32HudText.textContent = `ESP32 | YOLO: ${yoloState.title} · ENS: ${ensState.title}`;
    els.esp32HudLatency.textContent = `Y:${yolo.latency_ms}ms · E:${ens.latency_ms}ms`;
  }

  const action = resolveActionSummary(data);
  els.compareActionBanner.className = `compare-action-banner action-${action.key}`;
  els.compareActionBanner.textContent = `${action.title} — ${action.sub}`;

  if (els.ctxLatencyValue) {
    els.ctxLatencyValue.textContent = `YOLO ${yolo.latency_ms} ms · ENS ${ens.latency_ms} ms`;
  }
  if (els.healthBigScore) {
    els.healthBigScore.textContent = `${ens.confidence.toFixed(1)}%`;
  }
  if (els.healthBarRight) {
    els.healthBarRight.textContent = `${ens.confidence.toFixed(1)}%`;
  }
  updateInsightCard(yoloState, yolo, true, ens);
}

function resolveActionSummary(data) {
  if (state.modelMode === "compare" && data.ensemble && data.yolo) {
    const ensState = formatStatusLabel(data.ensemble.prediction, data.ensemble.confidence);
    const yoloState = formatStatusLabel(data.yolo.prediction, data.yolo.confidence);
    if (ensState.key === "berantakan" || yoloState.key === "berantakan") {
      return formatStatusLabel("berantakan", 100);
    }
    if (ensState.key === "rapi" && yoloState.key === "rapi") {
      return formatStatusLabel("rapi", 100);
    }
    return formatStatusLabel("rapi", state.threshold - 1);
  }
  const active = state.modelMode === "yolo" ? data.yolo : data.ensemble;
  if (!active) return formatStatusLabel("rapi", state.threshold - 1);
  return formatStatusLabel(active.prediction, active.confidence);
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
      const isRapi = s.expected === "rapi";
      const cls = isRapi ? "sample-rapi" : "sample-berantakan";
      const rowTone = isRapi ? "is-rapi" : "is-messy";
      const badgeTxt = isRapi ? "RAPI" : "ACAK";
      const barPct = isRapi ? 92 : 89;
      return `
        <button type="button" class="sample-card ${rowTone} ${idx === 0 ? "active" : ""}" data-sample-id="${s.id}" data-url="${s.url}" data-filename="${s.filename}">
          <span class="sample-left">
            <img class="sample-thumb" src="${s.url}" alt="${s.label}">
            <span class="sample-title">${s.label} · ${s.filename}</span>
          </span>
          <span class="sample-right">
            <span class="sample-mini-bar" aria-hidden="true"><span class="sample-mini-fill" style="width:${barPct}%"></span></span>
            <span class="sample-label ${cls}">${badgeTxt}</span>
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

// Camera Real-Time Logic (Browser getUserMedia + Backend OpenCV untuk Kinect)
function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

async function populateCameras() {
  const prevValue = els.camSelect.value;

  let backendDevices = [];
  try {
    const res = await fetch("/api/camera/devices");
    if (res.ok) {
      const data = await res.json();
      backendDevices = Array.isArray(data.devices) ? data.devices : [];
    }
  } catch (err) {
    console.warn("Gagal mengambil daftar kamera backend:", err);
  }

  let browserCams = [];
  if (navigator.mediaDevices?.enumerateDevices) {
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      browserCams = devices.filter((d) => d.kind === "videoinput");
    } catch (err) {
      console.warn("Gagal enumerasi kamera browser:", err);
    }
  }

  const hasKinectBackend = backendDevices.some((d) => d.is_kinect);
  const groups = [];

  if (backendDevices.length > 0) {
    const opts = backendDevices
      .map(
        (d) =>
          `<option value="backend:${d.index}">${escapeHtml(d.label)} [Server]</option>`
      )
      .join("");
    groups.push(`<optgroup label="Kamera USB Server (OpenCV · Kinect)">${opts}</optgroup>`);
  }

  const filteredBrowserCams = browserCams.filter((c) => {
    const label = (c.label || "").toLowerCase();
    if (hasKinectBackend && (label.includes("gspca") || label.includes("kinect"))) {
      return false;
    }
    return true;
  });

  if (filteredBrowserCams.length > 0) {
    const opts = filteredBrowserCams
      .map((c, idx) => {
        const val = c.deviceId ? `browser:${c.deviceId}` : "browser-default";
        const label = c.label || `Kamera Browser ${idx + 1}`;
        return `<option value="${escapeHtml(val)}">${escapeHtml(label)}</option>`;
      })
      .join("");
    groups.push(`<optgroup label="Kamera Browser (Webcam / HP / Virtual)">${opts}</optgroup>`);
  } else {
    groups.push(
      `<optgroup label="Kamera Browser (Webcam / HP / Virtual)">
        <option value="browser-default">Kamera Default (Browser)</option>
      </optgroup>`
    );
  }

  els.camSelect.innerHTML = groups.join("");

  const availableValues = Array.from(els.camSelect.options).map((o) => o.value);
  if (prevValue && availableValues.includes(prevValue)) {
    els.camSelect.value = prevValue;
  } else if (hasKinectBackend) {
    const kinectDev = backendDevices.find((d) => d.is_kinect);
    if (kinectDev) {
      els.camSelect.value = `backend:${kinectDev.index}`;
    }
  }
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
    const selectedVal = els.camSelect.value || "browser-default";
    const isBackend = selectedVal.startsWith("backend:");

    state.detectionPaused = false;
    state.cameraResponse = null;
    state.waitingFrameTicks = 0;
    state.cameraSmoothWindow = [];

    if (isBackend) {
      const deviceIdx = Number(selectedVal.slice("backend:".length));
      const startRes = await fetch(`/api/camera/start?device=${encodeURIComponent(deviceIdx)}`, {
        method: "POST",
      });
      const startData = await startRes.json().catch(() => ({}));
      if (!startRes.ok) {
        throw new Error(startData.detail || `Gagal membuka kamera /dev/video${deviceIdx}.`);
      }

      state.cameraBackend = true;
      state.backendDeviceIndex = deviceIdx;
      state.cameraActive = true;

      els.cameraVideo.srcObject = null;
      els.cameraVideo.classList.add("hidden");
      els.cameraBackendStream.src = `/api/camera/stream?device=${encodeURIComponent(deviceIdx)}&t=${Date.now()}`;
      els.cameraBackendStream.classList.remove("hidden");
    } else {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error(
          "Browser tidak mengizinkan kamera di alamat ini (butuh localhost atau HTTPS). Untuk Kinect/USB lokal, pilih opsi [Server] di daftar kamera."
        );
      }

      const deviceId = selectedVal.startsWith("browser:") ? selectedVal.slice("browser:".length) : "";
      const constraints = {
        video: deviceId
          ? { deviceId: { exact: deviceId }, width: { ideal: 960 } }
          : { facingMode: "environment", width: { ideal: 960 } },
        audio: false,
      };
      state.stream = await navigator.mediaDevices.getUserMedia(constraints);
      state.cameraBackend = false;
      state.backendDeviceIndex = null;
      state.cameraActive = true;

      els.cameraBackendStream.removeAttribute("src");
      els.cameraBackendStream.classList.add("hidden");
      els.cameraVideo.srcObject = state.stream;
      els.cameraVideo.classList.remove("hidden");
      try {
        await els.cameraVideo.play();
      } catch (playErr) {
        console.warn("Video play warning:", playErr);
      }

      await populateCameras();
    }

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

    setEngineStatus("live", state.cameraBackend ? "Kamera USB Aktif" : "Kamera Aktif");

    processCameraFrame();
  } catch (err) {
    alert(`Tidak dapat mengakses kamera: ${err.message}`);
  }
}

async function stopCamera() {
  if (state.loopTimer) {
    clearTimeout(state.loopTimer);
    state.loopTimer = null;
  }
  if (state.stream) {
    state.stream.getTracks().forEach((t) => t.stop());
    state.stream = null;
  }
  const wasBackend = state.cameraBackend;

  els.cameraVideo.srcObject = null;
  els.cameraVideo.classList.add("hidden");
  els.cameraBackendStream.removeAttribute("src");
  els.cameraBackendStream.classList.add("hidden");

  state.cameraActive = false;
  state.cameraBackend = false;
  state.backendDeviceIndex = null;
  state.detectionPaused = false;
  state.inFlight = false;
  state.cameraResponse = null;
  state.waitingFrameTicks = 0;
  state.cameraSmoothWindow = [];

  els.cameraIdleMsg.classList.remove("hidden");
  els.cameraHudTop.classList.add("hidden");
  els.btnSnapshot.disabled = true;
  els.btnPauseDetect.disabled = true;
  els.btnPauseDetect.innerHTML = `${SVG_ICONS.pause}<span>Jeda Deteksi</span>`;

  els.btnToggleCamera.className = "btn-primary";
  els.btnToggleCamera.innerHTML = `${SVG_ICONS.play}<span>Mulai Kamera</span>`;

  setEngineStatus("ready", "Model Siap");

  if (state.inputMode === "camera") {
    resetResultPanel("KAMERA BELUM AKTIF", "Tekan \"Mulai Kamera\" untuk memulai deteksi real-time.");
  }

  if (wasBackend) {
    try {
      await fetch("/api/camera/stop", { method: "POST", keepalive: true });
    } catch (_) {
      // Abaikan error cleanup
    }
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

function smoothModelResult(windowItems, key) {
  const valid = windowItems.map((item) => item?.[key]).filter(Boolean);
  if (valid.length === 0) return null;
  const latest = valid[valid.length - 1];
  const avgRapi = valid.reduce((acc, cur) => acc + (cur.probabilities?.rapi ?? 0), 0) / valid.length;
  const avgMessy = valid.reduce((acc, cur) => acc + (cur.probabilities?.berantakan ?? 0), 0) / valid.length;
  const prediction = avgRapi >= avgMessy ? "rapi" : "berantakan";
  const confidence = Number(Math.max(avgRapi, avgMessy).toFixed(2));
  return {
    ...latest,
    prediction,
    confidence,
    probabilities: {
      rapi: Number(avgRapi.toFixed(2)),
      berantakan: Number(avgMessy.toFixed(2)),
    },
  };
}

function applyTemporalSmoothing(data) {
  state.cameraSmoothWindow.push(data);
  if (state.cameraSmoothWindow.length > 4) {
    state.cameraSmoothWindow.shift();
  }
  const smoothed = { ...data };
  if (data.ensemble) {
    smoothed.ensemble = smoothModelResult(state.cameraSmoothWindow, "ensemble");
  }
  if (data.yolo) {
    smoothed.yolo = smoothModelResult(state.cameraSmoothWindow, "yolo");
  }
  if (smoothed.ensemble && smoothed.yolo) {
    smoothed.agreement = smoothed.ensemble.prediction === smoothed.yolo.prediction;
    smoothed.confidence_diff = Number(
      Math.abs(smoothed.ensemble.confidence - smoothed.yolo.confidence).toFixed(2)
    );
  }
  return smoothed;
}

async function processCameraFrame() {
  if (!state.cameraActive || state.detectionPaused || state.inFlight) return;

  if (
    !state.cameraBackend &&
    (els.cameraVideo.readyState < 2 || !els.cameraVideo.videoWidth || !els.cameraVideo.videoHeight)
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
    let res;
    if (state.cameraBackend) {
      const form = new FormData();
      form.append("device", String(state.backendDeviceIndex));
      form.append("mode", state.modelMode);
      form.append("include_visuals", "false");
      form.append("include_preview", "false");
      res = await fetch("/api/camera/predict", { method: "POST", body: form });
    } else {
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
      res = await fetch("/api/predict", { method: "POST", body: form });
    }

    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const errBody = await res.json();
        if (errBody?.detail) detail = errBody.detail;
      } catch (_) {
        // Abaikan jika bukan JSON
      }
      const msg =
        res.status === 404
          ? "Endpoint prediksi tidak ditemukan (404). Pastikan aplikasi dibuka lewat server FastAPI."
          : `Gagal memproses frame (${detail}).`;
      showCameraDiagnostic("LIVE | API ERROR", "GAGAL DETEKSI", msg, true);
      return;
    }

    if (state.cameraActive) {
      const data = await res.json();
      if (state.cameraActive) {
        const smoothed = applyTemporalSmoothing(data);
        renderResults(smoothed, "camera");
      }

      const elapsed = performance.now() - started;
      const fps = Math.min(30, Math.max(1, Math.round(1000 / Math.max(elapsed, state.intervalMs))));
      const activeLatency =
        state.modelMode === "yolo"
          ? data.yolo?.latency_ms
          : state.modelMode === "ensemble"
          ? data.ensemble?.latency_ms
          : Math.round((data.ensemble?.latency_ms || 0) + (data.yolo?.latency_ms || 0));

      els.hudFpsBadge.textContent = `${activeLatency} ms · ${fps} FPS`;
      els.systemStatusText.textContent = `${state.cameraBackend ? "Kamera USB Aktif" : "Kamera Aktif"} (${fps} FPS)`;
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

  const snapName = `snapshot_${new Date().toTimeString().slice(0, 8).replaceAll(":", "")}.jpg`;
  let previewUrl = "";
  let res;

  if (state.cameraBackend) {
    const form = new FormData();
    form.append("device", String(state.backendDeviceIndex));
    form.append("mode", state.modelMode);
    form.append("include_visuals", "true");
    form.append("include_preview", "true");
    res = await fetch("/api/camera/predict", { method: "POST", body: form });
  } else {
    const blob = await captureVideoBlob(0.92);
    if (!blob) return;
    previewUrl = URL.createObjectURL(blob);
    const file = new File([blob], snapName, { type: "image/jpeg" });
    const form = new FormData();
    form.append("file", file);
    form.append("mode", state.modelMode);
    form.append("include_visuals", "true");
    res = await fetch("/api/predict", { method: "POST", body: form });
  }

  if (!res.ok) return;
  const data = await res.json();
  if (!previewUrl && data.preview_url) {
    previewUrl = data.preview_url;
  }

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

// ESP32-CAM Logic
function setEsp32StatusText(text, tone = "neutral") {
  els.esp32StatusBadge.textContent = text;
  els.esp32StatusBadge.className =
    tone === "ok"
      ? "esp32-status-line status-ok"
      : tone === "err"
      ? "esp32-status-line status-err"
      : "esp32-status-line muted-text";
}

function updateEsp32LedButton(ledState) {
  state.esp32LedState = ledState === "on" ? "on" : "off";
  els.btnEsp32Led.innerHTML = `<span>LED ESP32: ${state.esp32LedState.toUpperCase()}</span>`;
  els.btnEsp32Led.className = state.esp32LedState === "on" ? "btn-danger" : "btn-outline";
}

async function discoverEsp32() {
  els.btnEsp32Discover.disabled = true;
  setEsp32StatusText("Mencari ESP32-CAM (UDP 4210 & probe 192.168.4.1 / shoesense-cam.local)...");
  try {
    const res = await fetch("/api/esp32/discover");
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Gagal mencari ESP32.");

    if (data.found && data.devices?.length) {
      const dev = data.devices[0];
      els.esp32UrlInput.value = dev.url || data.recommended_url;
      const devId = dev.device_id ? `${dev.device_id} · ` : "";
      const rssi = dev.rssi !== undefined ? ` · RSSI ${dev.rssi} dBm` : "";
      setEsp32StatusText(`Ditemukan: ${devId}${els.esp32UrlInput.value}${rssi}`, "ok");
    } else {
      setEsp32StatusText(
        "ESP32 tidak terdeteksi otomatis. Pastikan Wi-Fi tersambung ke ShoeSense-CAM atau isi IP manual.",
        "err"
      );
    }
  } catch (err) {
    setEsp32StatusText(err.message || "Gagal mencari ESP32.", "err");
  } finally {
    els.btnEsp32Discover.disabled = false;
  }
}

async function checkEsp32Status() {
  const url = els.esp32UrlInput.value.trim() || "http://192.168.4.1";
  els.btnEsp32Status.disabled = true;
  setEsp32StatusText(`Mengecek status ${url}...`);
  try {
    const res = await fetch(`/api/esp32/status?url=${encodeURIComponent(url)}`);
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Gagal cek status ESP32.");

    if (data.url) els.esp32UrlInput.value = data.url;
    const readyLabel = data.camera_ready === false ? "Kamera belum siap" : "Kamera Siap";
    const rssi = data.rssi !== undefined ? ` · RSSI ${data.rssi} dBm` : "";
    setEsp32StatusText(`Terhubung (${readyLabel}${rssi})`, data.camera_ready === false ? "err" : "ok");
  } catch (err) {
    setEsp32StatusText(err.message || "Tidak dapat terhubung ke ESP32.", "err");
  } finally {
    els.btnEsp32Status.disabled = false;
  }
}

async function toggleEsp32Led() {
  const url = els.esp32UrlInput.value.trim() || "http://192.168.4.1";
  const nextState = state.esp32LedState === "on" ? "off" : "on";
  els.btnEsp32Led.disabled = true;
  try {
    const form = new FormData();
    form.append("url", url);
    form.append("state", nextState);
    const res = await fetch("/api/esp32/led", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Gagal mengubah LED ESP32.");
    updateEsp32LedButton(data.state);
  } catch (err) {
    setEsp32StatusText(err.message || "Gagal kontrol LED ESP32.", "err");
  } finally {
    els.btnEsp32Led.disabled = false;
  }
}

const ESP32_WATCH_INTERVAL_MS = 550;
const ESP32_LEAVE_COOLDOWN_MS = 1500;

function setEsp32WatchBanner(variant, pillText, submetaText, messageText) {
  els.esp32WatchBanner.className = `esp32-watch-banner watch-${variant}`;
  els.esp32WatchPill.textContent = pillText;
  els.esp32WatchSubmeta.textContent = submetaText;
  els.esp32WatchMessage.textContent = messageText;
}

function showEsp32LiveFrame(previewUrl) {
  if (!previewUrl) return;
  els.esp32IdleMsg.classList.add("hidden");
  els.esp32Preview.src = previewUrl;
  els.esp32Preview.classList.remove("hidden");
  els.esp32HudTop.classList.remove("hidden");
}

function updateEsp32ActionBanner(data) {
  const action = resolveActionSummary(data);
  state.esp32LastAction = action;
  const variant = action.key === "rapi" ? "rapi" : action.key === "berantakan" ? "berantakan" : "cooldown";
  const prefix = state.esp32WatchActive ? "AUTO · HASIL TERAKHIR" : "HASIL DETEKSI";
  const submeta = state.esp32WatchActive ? "Menunggu orang berikutnya..." : "Capture Manual";
  setEsp32WatchBanner(variant, `${prefix} (${action.title})`, submeta, `${action.title} — ${action.sub}`);
}

function scheduleEsp32WatchLoop() {
  if (!state.esp32WatchActive) return;
  if (state.esp32WatchTimer) clearTimeout(state.esp32WatchTimer);
  state.esp32WatchTimer = setTimeout(pollEsp32WatchFrame, ESP32_WATCH_INTERVAL_MS);
}

function syncRightPanelWatchStatus(title, subText, tone = "neutral") {
  if (state.inputMode !== "esp32") return;

  const bannerToneClass =
    tone === "person"
      ? "banner-person"
      : tone === "cooldown"
      ? "banner-uncertain"
      : "banner-neutral";
  const agreeToneClass =
    tone === "person"
      ? "agree-person"
      : tone === "cooldown"
      ? "agree-diff"
      : "agree-neutral";

  els.statusBanner.className = `status-banner ${bannerToneClass}`;
  els.bannerIcon.innerHTML = tone === "cooldown" ? SVG_ICONS.clock : tone === "person" ? SVG_ICONS.alertTriangle : "";
  els.bannerLabel.textContent = title;
  els.bannerConfidence.textContent = "--%";
  if (subText) {
    els.bannerSub.textContent = subText;
    els.bannerSub.classList.remove("hidden");
  } else {
    els.bannerSub.classList.add("hidden");
  }

  els.compareAgreementBanner.className = `agreement-banner ${agreeToneClass}`;
  els.compareAgreementIcon.innerHTML = tone === "cooldown" ? SVG_ICONS.clock : tone === "person" ? SVG_ICONS.alertTriangle : "";
  els.compareAgreementText.textContent = subText ? `${title} — ${subText}` : title;
  els.compareActionBanner.className = "compare-action-banner hidden";
  els.compareActionBanner.textContent = "";
}

function startEsp32Watch() {
  if (state.esp32WatchActive) return;
  state.esp32WatchActive = true;
  state.esp32WatchPhase = "idle";
  state.esp32PersonLeftAt = null;
  state.esp32LastAction = null;
  state.esp32Response = null;
  state.esp32PreviewUrl = null;

  els.btnEsp32Watch.className = "btn-danger";
  els.btnEsp32Watch.innerHTML = `${SVG_ICONS.stop}<span>Hentikan Pantau</span>`;
  els.btnEsp32Capture.disabled = true;
  setEngineStatus("live", "ESP32 Auto-Pantau Aktif");

  setEsp32WatchBanner(
    "standby",
    "STANDBY",
    "Auto-Trigger: Aktif",
    "Kamera memantau area sandal. Menunggu manusia masuk ke frame..."
  );
  resetResultPanel(
    "STANDBY · MENUNGGU MANUSIA",
    "Kamera ESP32 aktif memantau. Klasifikasi baru berjalan setelah manusia masuk lalu keluar frame."
  );

  pollEsp32WatchFrame();
}

function stopEsp32Watch() {
  if (!state.esp32WatchActive) return;
  state.esp32WatchActive = false;
  state.esp32WatchPhase = "idle";
  state.esp32PersonLeftAt = null;
  if (state.esp32WatchTimer) {
    clearTimeout(state.esp32WatchTimer);
    state.esp32WatchTimer = null;
  }

  els.btnEsp32Watch.className = "btn-primary";
  els.btnEsp32Watch.innerHTML = `${SVG_ICONS.play}<span>Mulai Pantau Otomatis</span>`;
  els.btnEsp32Capture.disabled = false;
  setEngineStatus("ready", "Model Siap");

  if (state.esp32LastAction && state.esp32Response) {
    updateEsp32ActionBanner(state.esp32Response);
  } else {
    setEsp32WatchBanner(
      "neutral",
      "MODE SIAP",
      "Auto-Trigger: Nonaktif",
      "Pemantauan otomatis dihentikan. Tekan \"Mulai Pantau Otomatis\" atau \"Ambil Foto & Prediksi\"."
    );
    resetResultPanel(
      "ESP32-CAM SIAP",
      "Pilih \"Mulai Pantau Otomatis\" atau \"Ambil Foto & Prediksi\" manual."
    );
  }
}

async function pollEsp32WatchFrame() {
  if (!state.esp32WatchActive || state.esp32InFlight) {
    if (state.esp32WatchActive && state.esp32InFlight) scheduleEsp32WatchLoop();
    return;
  }

  state.esp32InFlight = true;
  const url = els.esp32UrlInput.value.trim() || "http://192.168.4.1";
  const cooldownDone =
    state.esp32WatchPhase === "cooldown" &&
    state.esp32PersonLeftAt !== null &&
    Date.now() - state.esp32PersonLeftAt >= ESP32_LEAVE_COOLDOWN_MS;

  try {
    const form = new FormData();
    form.append("url", url);
    form.append("mode", state.modelMode);
    form.append("allow_classify", cooldownDone ? "true" : "false");
    form.append("include_visuals", "true");
    form.append("auto_led", els.esp32AutoLed.checked ? "true" : "false");
    form.append("threshold", String(state.threshold));
    form.append("person_conf", "0.40");

    const res = await fetch("/api/esp32/watch-frame", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Gagal memantau ESP32-CAM.");
    if (!state.esp32WatchActive) return;

    if (data.esp32_url) els.esp32UrlInput.value = data.esp32_url;
    const person = data.person || {};
    setEsp32StatusText(`Auto-Pantau aktif · Terhubung ke ${els.esp32UrlInput.value}`, "ok");

    if (data.classified && data.classification) {
      state.esp32WatchPhase = "idle";
      state.esp32PersonLeftAt = null;
      if (data.classification.led_status?.ok) {
        updateEsp32LedButton(data.classification.led_status.state);
      }
      renderResults(data.classification, "esp32");
      updateEsp32ActionBanner(data.classification);
      pushHistory("esp32_auto_capture.jpg", data.classification);
      return;
    }

    showEsp32LiveFrame(person.preview_url);

    if (person.person_detected) {
      const enteredNewCycle = state.esp32WatchPhase !== "person_present";
      state.esp32WatchPhase = "person_present";
      state.esp32PersonLeftAt = null;
      state.esp32LastAction = null;
      state.esp32Response = null;

      const confPct = Number(person.max_confidence || 0).toFixed(0);
      const msg = `Orang terdeteksi (${person.person_count} org, ${confPct}%). Klasifikasi ditahan sampai orang keluar frame...`;

      els.esp32HudBadge.className = "hud-badge hud-uncertain";
      els.esp32HudText.textContent = `ESP32 | MANUSIA (${person.person_count}) · SIAP-SIAP`;
      els.esp32HudLatency.textContent = `${person.latency_ms ?? "--"} ms`;
      setEsp32WatchBanner(
        "person",
        "MANUSIA TERDETEKSI",
        `Keyakinan: ${confPct}%`,
        msg
      );
      if (enteredNewCycle) {
        resetResultPanel("MANUSIA TERDETEKSI · SIAP-SIAP", msg);
      }
      syncRightPanelWatchStatus("MANUSIA TERDETEKSI · SIAP-SIAP", msg, "person");
    } else if (state.esp32WatchPhase === "person_present") {
      state.esp32WatchPhase = "cooldown";
      state.esp32PersonLeftAt = Date.now();
      const msg = "Manusia keluar frame. Memastikan area kosong selama 1,5 detik sebelum capture & klasifikasi...";

      els.esp32HudBadge.className = "hud-badge hud-uncertain";
      els.esp32HudText.textContent = "ESP32 | KELUAR FRAME · STABILISASI";
      els.esp32HudLatency.textContent = `${person.latency_ms ?? "--"} ms`;
      setEsp32WatchBanner(
        "cooldown",
        "KELUAR FRAME",
        "Jeda 1,5 detik...",
        msg
      );
      syncRightPanelWatchStatus("KELUAR FRAME · STABILISASI", msg, "cooldown");
    } else if (state.esp32WatchPhase === "cooldown") {
      const remaining = Math.max(
        0,
        ((ESP32_LEAVE_COOLDOWN_MS - (Date.now() - (state.esp32PersonLeftAt || Date.now()))) / 1000)
      );
      const msg = "Area sudah kosong. Menjalankan capture dan klasifikasi kerapian sandal...";
      els.esp32HudBadge.className = "hud-badge hud-uncertain";
      els.esp32HudText.textContent = "ESP32 | MENGAMBIL FOTO...";
      els.esp32HudLatency.textContent = `${person.latency_ms ?? "--"} ms`;
      setEsp32WatchBanner(
        "cooldown",
        "MEMOTRET & MENILAI",
        remaining > 0 ? `Tunggu ${remaining.toFixed(1)} dtk` : "Memproses...",
        msg
      );
      syncRightPanelWatchStatus("MEMOTRET & MENGKLASIFIKASI...", msg, "cooldown");
    } else {
      state.esp32WatchPhase = "idle";
      if (state.esp32LastAction && state.esp32Response) {
        updateEsp32ActionBanner(state.esp32Response);
      } else {
        const msg = "Area kosong. Menunggu manusia masuk ke frame sebelum klasifikasi berjalan...";
        els.esp32HudBadge.className = "hud-badge hud-uncertain";
        els.esp32HudText.textContent = "ESP32 | STANDBY · AREA KOSONG";
        els.esp32HudLatency.textContent = `${person.latency_ms ?? "--"} ms`;
        setEsp32WatchBanner(
          "standby",
          "STANDBY",
          "Auto-Trigger: Aktif",
          msg
        );
        syncRightPanelWatchStatus("STANDBY · MENUNGGU MANUSIA", msg, "neutral");
      }
    }
  } catch (err) {
    setEsp32StatusText(err.message || "Koneksi auto-pantau ESP32 terganggu.", "err");
    setEsp32WatchBanner(
      "cooldown",
      "KONEKSI TERGANGGU",
      "Mencoba ulang...",
      err.message || "Gagal mengambil frame dari ESP32-CAM. Pastikan Wi-Fi terhubung."
    );
  } finally {
    state.esp32InFlight = false;
    scheduleEsp32WatchLoop();
  }
}

async function captureAndPredictEsp32() {
  if (state.esp32InFlight) return;
  state.esp32InFlight = true;

  const url = els.esp32UrlInput.value.trim() || "http://192.168.4.1";
  els.esp32Loading.classList.remove("hidden");
  els.btnEsp32Capture.disabled = true;

  try {
    const form = new FormData();
    form.append("url", url);
    form.append("mode", state.modelMode);
    form.append("include_visuals", "true");
    form.append("auto_led", els.esp32AutoLed.checked ? "true" : "false");
    form.append("threshold", String(state.threshold));

    const res = await fetch("/api/esp32/capture-predict", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Gagal mengambil foto dari ESP32.");

    if (data.esp32_url) els.esp32UrlInput.value = data.esp32_url;
    if (data.led_status?.ok) {
      updateEsp32LedButton(data.led_status.state);
    }

    setEsp32StatusText(`Terhubung · Foto terbaru berhasil diambil dari ${url}`, "ok");
    renderResults(data, "esp32");
    updateEsp32ActionBanner(data);
    pushHistory("esp32_capture.jpg", data);
  } catch (err) {
    setEsp32StatusText(err.message || "Gagal mengambil foto dari ESP32.", "err");
  } finally {
    state.esp32InFlight = false;
    els.esp32Loading.classList.add("hidden");
    els.btnEsp32Capture.disabled = state.esp32WatchActive;
  }
}

// Event Listeners
els.switchBtns.forEach((btn) => {
  btn.addEventListener("click", () => {
    els.switchBtns.forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.modelMode = btn.dataset.model;
    state.cameraSmoothWindow = [];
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
    } else if (state.inputMode === "esp32") {
      if (state.esp32Response && state.esp32Response.mode === state.modelMode) {
        renderResults(state.esp32Response, "esp32");
      } else if (state.esp32WatchActive) {
        resetResultPanel(
          "AUTO-PANTAU AKTIF",
          "Mode model diganti. Menunggu siklus deteksi manusia masuk lalu keluar frame..."
        );
      } else {
        resetResultPanel(
          "ESP32-CAM SIAP",
          "Pilih \"Mulai Pantau Otomatis\" (skenario deteksi manusia) atau \"Ambil Foto & Prediksi\" manual."
        );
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

    if (state.inputMode !== "camera" && state.cameraActive) {
      stopCamera();
    }
    if (state.inputMode !== "esp32" && state.esp32WatchActive) {
      stopEsp32Watch();
    }

    if (state.inputMode === "upload") {
      if (state.uploadResponse && state.uploadResponse.mode === state.modelMode) {
        renderResults(state.uploadResponse, "upload");
      } else if (state.currentSource) {
        runPredictionOnCurrentSource();
      } else {
        resetResultPanel("MENUNGGU INPUT", "Unggah foto atau pilih sampel uji cepat.");
      }
    } else if (state.inputMode === "camera") {
      populateCameras();
      if (!state.cameraActive) {
        els.cameraVideo.classList.add("hidden");
        els.cameraBackendStream.classList.add("hidden");
        els.cameraIdleMsg.classList.remove("hidden");
        els.cameraHudTop.classList.add("hidden");
        resetResultPanel("KAMERA BELUM AKTIF", "Tekan \"Mulai Kamera\" untuk memulai deteksi real-time.");
      } else if (state.cameraResponse) {
        renderResults(state.cameraResponse, "camera");
      }
    } else {
      if (state.esp32Response && state.esp32Response.mode === state.modelMode) {
        renderResults(state.esp32Response, "esp32");
      } else {
        resetResultPanel(
          "ESP32-CAM SIAP",
          "Pilih \"Mulai Pantau Otomatis\" (skenario deteksi manusia) atau \"Ambil Foto & Prediksi\" manual."
        );
      }
    }
  });
});

els.visBtns.forEach((btn) => {
  btn.addEventListener("click", () => {
    els.visBtns.forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.visMode = btn.dataset.vis;
    if (state.inputMode === "esp32") {
      updateEsp32PreviewDisplay();
    } else {
      updatePreviewDisplay();
    }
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

els.camSelect.addEventListener("change", async () => {
  if (state.cameraActive) {
    await stopCamera();
    await startCamera();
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
  if (els.yoloThresholdMirror) {
    els.yoloThresholdMirror.textContent = `${state.threshold}%`;
  }
  if (state.inputMode === "upload" && state.uploadResponse) {
    renderResults(state.uploadResponse, "upload");
  } else if (state.inputMode === "camera" && state.cameraActive && state.cameraResponse) {
    renderResults(state.cameraResponse, "camera");
  } else if (state.inputMode === "esp32" && state.esp32Response) {
    renderResults(state.esp32Response, "esp32");
  }
});

window.addEventListener("beforeunload", () => {
  if (state.cameraActive && state.cameraBackend && navigator.sendBeacon) {
    navigator.sendBeacon("/api/camera/stop");
  }
});

els.btnEsp32Discover.addEventListener("click", discoverEsp32);
els.btnEsp32Status.addEventListener("click", checkEsp32Status);
els.btnEsp32Watch.addEventListener("click", () => {
  if (state.esp32WatchActive) {
    stopEsp32Watch();
  } else {
    startEsp32Watch();
  }
});
els.btnEsp32Capture.addEventListener("click", captureAndPredictEsp32);
els.btnEsp32Led.addEventListener("click", toggleEsp32Led);

function openBenchmarkDrawer() {
  els.modelInfoModal.classList.remove("hidden");
}

function closeBenchmarkDrawer() {
  els.modelInfoModal.classList.add("hidden");
}

els.btnInfoModel.addEventListener("click", openBenchmarkDrawer);
if (els.btnBenchCircle) els.btnBenchCircle.addEventListener("click", openBenchmarkDrawer);
if (els.navBenchmarkBtn) els.navBenchmarkBtn.addEventListener("click", openBenchmarkDrawer);
if (els.btnOpenBenchInline) els.btnOpenBenchInline.addEventListener("click", openBenchmarkDrawer);
if (els.navCompareBtn) {
  els.navCompareBtn.addEventListener("click", () => {
    const compareSwitch = Array.from(els.switchBtns).find((b) => b.dataset.model === "compare");
    if (compareSwitch) compareSwitch.click();
  });
}

els.btnCloseModal.addEventListener("click", closeBenchmarkDrawer);

els.modelInfoModal.addEventListener("click", (e) => {
  if (e.target === els.modelInfoModal) {
    closeBenchmarkDrawer();
  }
});

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !els.modelInfoModal.classList.contains("hidden")) {
    closeBenchmarkDrawer();
  }
});

// Init
syncVisibility();
renderSpectrumBars(null, "rapi");
renderInsightSpark("ok", 90);
loadQuickSamples();
populateCameras();
