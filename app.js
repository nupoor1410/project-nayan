/**
 * Project NAYAN — Phase 1 Main Application Controller
 *
 * Modular direction model: defaults to 4 cardinal directions (UP, RIGHT, DOWN, LEFT)
 * for maximum reliability. Additional presets (such as compass8) can be switched
 * via the tuning drawer or extended in eyeTracker.js without rewriting app logic.
 *
 * Strictly local processing: video frames from getUserMedia are analyzed
 * in-memory by MediaPipe FaceLandmarker and never recorded or uploaded.
 */

import {
  DEFAULT_PRESET_ID,
  DIRECTION_META,
  DIRECTION_PRESETS,
  EYE_LANDMARKS,
  FeatureSmoother,
  GazeClassifier,
  buildCalibrationOrder,
  buildCsvExport,
  extractEyeFeatures,
} from "./eyeTracker.js";

const MEDIAPIPE_PKG_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/+esm";
const MEDIAPIPE_WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm";
const FACE_LANDMARKER_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task";
const MODEL_PREF_KEY = "nayan_phase1_model_v1";

// DOM references
const el = {
  btnCameraToggle: document.getElementById("btnCameraToggle"),
  btnWakeLock: document.getElementById("btnWakeLock"),
  btnAudio: document.getElementById("btnAudio"),
  btnMirror: document.getElementById("btnMirror"),
  btnGuide: document.getElementById("btnGuide"),
  resPreset: document.getElementById("resPreset"),
  cameraSelect: document.getElementById("cameraSelect"),
  statusBanner: document.getElementById("statusBanner"),
  statusBannerText: document.getElementById("statusBannerText"),

  trackingStateBadge: document.getElementById("trackingStateBadge"),
  delegateBadge: document.getElementById("delegateBadge"),
  headRollWarning: document.getElementById("headRollWarning"),

  videoStage: document.getElementById("videoStage"),
  video: document.getElementById("video"),
  overlay: document.getElementById("overlay"),
  viewportEmpty: document.getElementById("viewportEmpty"),
  viewportDirText: document.getElementById("viewportDirText"),
  viewportDirSub: document.getElementById("viewportDirSub"),

  zoomRow: document.getElementById("zoomRow"),
  zoomSlider: document.getElementById("zoomSlider"),
  zoomValue: document.getElementById("zoomValue"),

  loupeLeft: document.getElementById("loupeLeft"),
  loupeRight: document.getElementById("loupeRight"),
  loupeLeftTitle: document.getElementById("loupeLeftTitle"),
  loupeRightTitle: document.getElementById("loupeRightTitle"),
  leftEyeMetrics: document.getElementById("leftEyeMetrics"),
  rightEyeMetrics: document.getElementById("rightEyeMetrics"),

  metricRes: document.getElementById("metricRes"),
  metricFps: document.getElementById("metricFps"),
  metricIris: document.getElementById("metricIris"),
  metricEar: document.getElementById("metricEar"),
  metricVec: document.getElementById("metricVec"),

  modelSelect: document.getElementById("modelSelect"),
  smoothingSlider: document.getElementById("smoothingSlider"),
  smoothingValue: document.getElementById("smoothingValue"),
  deadzoneSlider: document.getElementById("deadzoneSlider"),
  deadzoneValue: document.getElementById("deadzoneValue"),
  blinkSlider: document.getElementById("blinkSlider"),
  blinkValue: document.getElementById("blinkValue"),
  capabilitiesPre: document.getElementById("capabilitiesPre"),

  modeDescription: document.getElementById("modeDescription"),
  calibrationStatusChip: document.getElementById("calibrationStatusChip"),
  readoutDir: document.getElementById("readoutDir"),
  readoutConf: document.getElementById("readoutConf"),
  confidenceFill: document.getElementById("confidenceFill"),
  compassGrid: document.getElementById("compassGrid"),
  vectorCanvas: document.getElementById("vectorCanvas"),

  tabButtons: Array.from(document.querySelectorAll(".tab-btn")),
  panelLive: document.getElementById("panelLive"),
  panelCalibrate: document.getElementById("panelCalibrate"),
  panelTest: document.getElementById("panelTest"),

  liveIntroText: document.getElementById("liveIntroText"),
  btnSetCenter: document.getElementById("btnSetCenter"),
  btnGoCalibrate: document.getElementById("btnGoCalibrate"),
  btnResetCal: document.getElementById("btnResetCal"),

  calProgress: document.getElementById("calProgress"),
  btnCalAuto: document.getElementById("btnCalAuto"),
  calTargetArrow: document.getElementById("calTargetArrow"),
  calTargetName: document.getElementById("calTargetName"),
  calTargetHint: document.getElementById("calTargetHint"),
  calCaptureFill: document.getElementById("calCaptureFill"),
  btnCalCapture: document.getElementById("btnCalCapture"),
  btnCalSkip: document.getElementById("btnCalSkip"),
  btnCalBack: document.getElementById("btnCalBack"),
  btnCalReset: document.getElementById("btnCalReset"),

  chkDirectTransitions: document.getElementById("chkDirectTransitions"),
  testIdleBox: document.getElementById("testIdleBox"),
  testActiveBox: document.getElementById("testActiveBox"),
  testResultBox: document.getElementById("testResultBox"),
  testIntroText: document.getElementById("testIntroText"),
  btnStartTest: document.getElementById("btnStartTest"),
  testProgress: document.getElementById("testProgress"),
  testScoreLive: document.getElementById("testScoreLive"),
  testTargetArrow: document.getElementById("testTargetArrow"),
  testTargetName: document.getElementById("testTargetName"),
  testLiveGuess: document.getElementById("testLiveGuess"),
  btnTestRecord: document.getElementById("btnTestRecord"),
  btnTestStop: document.getElementById("btnTestStop"),
  testAccuracyBig: document.getElementById("testAccuracyBig"),
  testSummaryText: document.getElementById("testSummaryText"),
  testWeakestText: document.getElementById("testWeakestText"),
  testPerDirGrid: document.getElementById("testPerDirGrid"),
  btnExportCsv: document.getElementById("btnExportCsv"),
  btnExportJson: document.getElementById("btnExportJson"),

  edgeTargetOverlay: document.getElementById("edgeTargetOverlay"),
};

const overlayCtx = el.overlay.getContext("2d");
const loupeLeftCtx = el.loupeLeft.getContext("2d");
const loupeRightCtx = el.loupeRight.getContext("2d");
const vectorCtx = el.vectorCanvas.getContext("2d");
const dirTiles = new Map(
  Array.from(el.compassGrid.querySelectorAll(".dir-tile")).map((btn) => [btn.dataset.dir, btn])
);

// Active modular direction preset (defaults to cardinal4: UP, RIGHT, DOWN, LEFT)
let activePresetId = loadSavedPresetId();
let activePreset = DIRECTION_PRESETS[activePresetId] || DIRECTION_PRESETS[DEFAULT_PRESET_ID];
let calibrationOrder = buildCalibrationOrder(activePreset.directions, true);

// App state
const smoother = new FeatureSmoother(0.45);
const classifier = new GazeClassifier(activePreset.directions);

let stream = null;
let videoTrack = null;
let faceLandmarker = null;
let activeDelegate = null;
let running = false;
let rafId = null;
let lastVideoTime = -1;
let lastTimestampMs = 0;

let isMirrored = true;
let showGuide = true;
let audioEnabled = true;
let wakeLockSentinel = null;
let currentMode = "live"; // "live" | "calibrate" | "test"

let latestRawFeature = null;
let latestSmoothFeature = null;
let latestClassification = null;
let blinkActive = false;
let blinkRecoveryUntil = 0;

// FPS measurement
const frameTimes = [];

// Calibration state
let calIndex = 0;
let calAutoMode = false;
let calCapture = null; // { code, startMs, durationMs, samples: [], countdownUntil? }

// Test round state
let testQueue = [];
let testIndex = 0;
let testTrials = [];
let testActive = false;
let testHoldActive = null; // { startMs, durationMs, samples: [] }

function loadSavedPresetId() {
  try {
    const saved = localStorage.getItem(MODEL_PREF_KEY);
    if (saved && DIRECTION_PRESETS[saved]) return saved;
  } catch {
    // Ignore storage errors
  }
  return DEFAULT_PRESET_ID;
}

function savePresetId(presetId) {
  try {
    localStorage.setItem(MODEL_PREF_KEY, presetId);
  } catch {
    // Ignore storage errors
  }
}

function applyDirectionPreset(presetId, notify = false) {
  const preset = DIRECTION_PRESETS[presetId] || DIRECTION_PRESETS[DEFAULT_PRESET_ID];
  activePresetId = preset.id;
  activePreset = preset;
  calibrationOrder = buildCalibrationOrder(preset.directions, true);
  classifier.setActiveDirections(preset.directions);
  savePresetId(preset.id);

  // Cancel any in-progress calibration or test cleanly
  calCapture = null;
  calIndex = 0;
  testActive = false;
  testHoldActive = null;
  el.calCaptureFill.style.width = "0%";
  el.btnCalCapture.disabled = !running;
  el.btnCalCapture.textContent = "Capture (~1s)";
  el.testActiveBox.classList.add("hidden");
  el.testIdleBox.classList.remove("hidden");
  el.testResultBox.classList.add("hidden");

  // Update compass visibility for active preset
  const activeSet = new Set(["C", ...preset.directions]);
  const isFourDir = preset.directions.length === 4 && preset.directions.every((d) => ["N", "E", "S", "W"].includes(d));
  el.compassGrid.classList.toggle("is-4dir", isFourDir);
  for (const [code, tile] of dirTiles.entries()) {
    const visible = activeSet.has(code);
    tile.classList.toggle("is-diagonal", !visible);
    tile.classList.remove("is-target", "is-active");
  }

  // Sync selector & copy
  if (el.modelSelect) el.modelSelect.value = preset.id;
  const labels = preset.directions.map((d) => DIRECTION_META[d].label).join(", ");
  const totalPrompts = preset.directions.length * preset.testRepeatsPerDir;
  el.liveIntroText.innerHTML = `Focused on <strong>${labels}</strong>. Confirm both irises lock cleanly in the zoom views above.`;
  el.testIntroText.textContent = `Runs a short randomized round (${totalPrompts} prompts: ${preset.testRepeatsPerDir} per direction) to measure how accurately the camera separates ${labels}. Stop anytime if she feels tired.`;
  el.btnStartTest.textContent = `Start ${totalPrompts}-Prompt Test`;

  refreshCalibrationBadges();
  if (currentMode === "calibrate") renderCalibrationStep();
  else updateEdgeTargetCue(null);

  if (notify) {
    showBanner(`Switched to ${preset.name}: ${labels}. Existing saved direction samples were preserved.`, "info");
  }
}

// Soft Web Audio cue
let audioCtx = null;
function playTone(freq = 660, durationMs = 70, gain = 0.04) {
  if (!audioEnabled) return;
  try {
    if (!audioCtx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return;
      audioCtx = new AC();
    }
    if (audioCtx.state === "suspended") audioCtx.resume();
    const osc = audioCtx.createOscillator();
    const g = audioCtx.createGain();
    osc.type = "sine";
    osc.frequency.value = freq;
    g.gain.value = gain;
    osc.connect(g);
    g.connect(audioCtx.destination);
    osc.start();
    osc.stop(audioCtx.currentTime + durationMs / 1000);
  } catch {
    // Ignore audio errors
  }
}

function showBanner(text, kind = "info") {
  el.statusBanner.className = `status-banner is-${kind}`;
  el.statusBannerText.textContent = text;
}

function hideBanner() {
  el.statusBanner.classList.add("hidden");
}

function checkSecureContext() {
  if (!window.isSecureContext) {
    showBanner(
      "Camera access requires HTTPS or localhost. On Android Chrome, open this page over HTTPS or via USB adb reverse to http://localhost.",
      "warn"
    );
    return false;
  }
  return true;
}

async function initFaceLandmarker() {
  if (faceLandmarker) return faceLandmarker;

  showBanner("Loading local MediaPipe eye model (first load downloads ~4 MB once into browser cache)…", "info");

  const visionModule = await import(MEDIAPIPE_PKG_URL);
  const { FaceLandmarker, FilesetResolver } = visionModule;
  const vision = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_URL);

  const createWithDelegate = async (delegate) =>
    FaceLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: FACE_LANDMARKER_MODEL_URL,
        delegate,
      },
      runningMode: "VIDEO",
      numFaces: 1,
      minFaceDetectionConfidence: 0.5,
      minFacePresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
      outputFaceBlendshapes: true,
      outputFacialTransformationMatrixes: false,
    });

  try {
    faceLandmarker = await createWithDelegate("GPU");
    activeDelegate = "GPU";
  } catch (gpuErr) {
    console.warn("GPU delegate failed, falling back to CPU:", gpuErr);
    faceLandmarker = await createWithDelegate("CPU");
    activeDelegate = "CPU";
  }

  el.delegateBadge.textContent = `${activeDelegate} local`;
  el.delegateBadge.classList.remove("hidden");
  hideBanner();
  return faceLandmarker;
}

function buildVideoConstraints(deviceId = null) {
  const preset = el.resPreset.value;
  const constraints = {
    audio: false,
    video: {},
  };

  if (deviceId) {
    constraints.video.deviceId = { exact: deviceId };
  } else {
    constraints.video.facingMode = { ideal: "user" };
  }

  if (preset === "1080p") {
    constraints.video.width = { ideal: 1920 };
    constraints.video.height = { ideal: 1080 };
  } else if (preset === "720p") {
    constraints.video.width = { ideal: 1280 };
    constraints.video.height = { ideal: 720 };
  } else if (preset === "480p") {
    constraints.video.width = { ideal: 640 };
    constraints.video.height = { ideal: 480 };
  } else {
    constraints.video.width = { ideal: 1920 };
    constraints.video.height = { ideal: 1080 };
    constraints.video.frameRate = { ideal: 30 };
  }

  return constraints;
}

async function populateCameraList(activeDeviceId) {
  if (!navigator.mediaDevices?.enumerateDevices) return;
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const videos = devices.filter((d) => d.kind === "videoinput");
    if (videos.length <= 1) {
      el.cameraSelect.classList.add("hidden");
      return;
    }

    el.cameraSelect.innerHTML = "";
    videos.forEach((dev, i) => {
      const opt = document.createElement("option");
      opt.value = dev.deviceId;
      opt.textContent = dev.label || `Camera ${i + 1}`;
      if (dev.deviceId === activeDeviceId) opt.selected = true;
      el.cameraSelect.appendChild(opt);
    });
    el.cameraSelect.classList.remove("hidden");
  } catch {
    // Ignore enumerateDevices failures
  }
}

function inspectAndDisplayCapabilities(track) {
  if (!track) return;
  const settings = track.getSettings ? track.getSettings() : {};
  const capabilities = track.getCapabilities ? track.getCapabilities() : null;

  if (capabilities && capabilities.zoom && typeof capabilities.zoom.max === "number" && capabilities.zoom.max > capabilities.zoom.min) {
    const z = capabilities.zoom;
    el.zoomSlider.min = z.min;
    el.zoomSlider.max = z.max;
    el.zoomSlider.step = z.step || 0.1;
    const currentZoom = settings.zoom ?? z.min;
    el.zoomSlider.value = currentZoom;
    el.zoomValue.textContent = `${Number(currentZoom).toFixed(1)}×`;
    el.zoomRow.classList.remove("hidden");
  } else {
    el.zoomRow.classList.add("hidden");
  }

  const report = {
    delivered_video_element: `${el.video.videoWidth}×${el.video.videoHeight}`,
    track_label: track.label || "Front camera",
    settings,
    capabilities: capabilities || "getCapabilities() not supported by this browser",
  };
  el.capabilitiesPre.textContent = JSON.stringify(report, null, 2);
}

async function startCamera(deviceId = null) {
  if (!checkSecureContext()) return;
  if (!navigator.mediaDevices?.getUserMedia) {
    showBanner("This browser does not support camera access (getUserMedia). Please use Chrome on Android.", "error");
    return;
  }

  el.btnCameraToggle.disabled = true;
  el.btnCameraToggle.textContent = "Starting…";
  stopCameraStreamOnly();

  try {
    try {
      stream = await navigator.mediaDevices.getUserMedia(buildVideoConstraints(deviceId));
    } catch (firstErr) {
      console.warn("Retrying with minimal front camera constraints:", firstErr);
      stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user" }, audio: false });
    }

    videoTrack = stream.getVideoTracks()[0];
    el.video.srcObject = stream;
    await el.video.play();

    const activeId = videoTrack.getSettings ? videoTrack.getSettings().deviceId : null;
    await populateCameraList(activeId);
    inspectAndDisplayCapabilities(videoTrack);

    el.viewportEmpty.classList.add("hidden");
    el.btnCameraToggle.textContent = "Stop Camera";
    el.btnCameraToggle.classList.remove("btn-primary");
    el.btnCameraToggle.classList.add("btn-danger");
    el.btnCameraToggle.disabled = false;

    el.trackingStateBadge.textContent = "Loading Model…";
    el.trackingStateBadge.className = "state-badge state-warn";

    await initFaceLandmarker();

    running = true;
    lastVideoTime = -1;
    frameTimes.length = 0;
    smoother.reset();

    el.btnSetCenter.disabled = false;
    el.btnCalCapture.disabled = false;
    el.btnStartTest.disabled = false;

    el.trackingStateBadge.textContent = "Tracking Live";
    el.trackingStateBadge.className = "state-badge state-live";

    loop();
  } catch (err) {
    console.error("Camera/model startup error:", err);
    stopCamera();
    const message = err?.name === "NotAllowedError"
      ? "Camera permission was denied. Please allow camera access in Chrome site settings and try again."
      : `Could not start camera or eye model: ${err?.message || err}`;
    showBanner(message, "error");
    el.btnCameraToggle.disabled = false;
  }
}

function stopCameraStreamOnly() {
  if (stream) {
    for (const t of stream.getTracks()) t.stop();
    stream = null;
    videoTrack = null;
  }
  el.video.srcObject = null;
}

function stopCamera() {
  running = false;
  if (rafId !== null) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }
  stopCameraStreamOnly();
  calCapture = null;
  testHoldActive = null;

  latestRawFeature = null;
  latestSmoothFeature = null;
  latestClassification = null;

  el.viewportEmpty.classList.remove("hidden");
  el.btnCameraToggle.textContent = "Start Camera";
  el.btnCameraToggle.classList.remove("btn-danger");
  el.btnCameraToggle.classList.add("btn-primary");
  el.btnCameraToggle.disabled = false;

  el.trackingStateBadge.textContent = "Camera Off";
  el.trackingStateBadge.className = "state-badge state-idle";
  el.headRollWarning.classList.add("hidden");

  el.btnSetCenter.disabled = true;
  el.btnCalCapture.disabled = true;
  el.btnStartTest.disabled = true;

  overlayCtx.clearRect(0, 0, el.overlay.width, el.overlay.height);
  clearLoupe(loupeLeftCtx, el.loupeLeft);
  clearLoupe(loupeRightCtx, el.loupeRight);
  vectorCtx.clearRect(0, 0, el.vectorCanvas.width, el.vectorCanvas.height);
  setActiveCompassTile(null);
  updateEdgeTargetCue(null);

  el.viewportDirText.textContent = "—";
  el.viewportDirSub.textContent = "Waiting for camera";
  el.readoutDir.textContent = "—";
  el.readoutDir.className = "readout-dir";
  el.readoutConf.textContent = "Camera off";
  el.confidenceFill.style.width = "0%";
}

function clearLoupe(ctx, canvas) {
  ctx.fillStyle = "#141b24";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = "#7c8ea3";
  ctx.font = "12px Inter, sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText("No eye detected", canvas.width / 2, canvas.height / 2);
}

function drawEyeOverlay(ctx, landmarks, eyeDef, eyeMeas, w, h) {
  ctx.beginPath();
  eyeDef.contour.forEach((idx, i) => {
    const px = landmarks[idx].x * w;
    const py = landmarks[idx].y * h;
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  });
  ctx.closePath();
  ctx.strokeStyle = "rgba(110, 231, 216, 0.85)";
  ctx.lineWidth = Math.max(1.5, w / 640);
  ctx.stroke();

  ctx.beginPath();
  ctx.moveTo(eyeMeas.outerPx.x, eyeMeas.outerPx.y);
  ctx.lineTo(eyeMeas.innerPx.x, eyeMeas.innerPx.y);
  ctx.strokeStyle = "rgba(255, 255, 255, 0.35)";
  ctx.lineWidth = 1;
  ctx.stroke();

  const r = eyeMeas.irisWidthPx * 0.5;
  ctx.beginPath();
  ctx.arc(eyeMeas.irisPx.x, eyeMeas.irisPx.y, Math.max(2, r), 0, Math.PI * 2);
  ctx.strokeStyle = "#facc15";
  ctx.lineWidth = Math.max(1.6, w / 520);
  ctx.stroke();

  ctx.beginPath();
  ctx.arc(eyeMeas.irisPx.x, eyeMeas.irisPx.y, Math.max(2, w / 360), 0, Math.PI * 2);
  ctx.fillStyle = "#facc15";
  ctx.fill();
}

function drawMagnifiedLoupe(ctx, canvas, video, eyeMeas, mirrored) {
  const cw = canvas.width;
  const ch = canvas.height;
  ctx.clearRect(0, 0, cw, ch);

  const vw = video.videoWidth;
  const vh = video.videoHeight;
  if (!eyeMeas || !vw || !vh) {
    clearLoupe(ctx, canvas);
    return;
  }

  // Clamp source crop inside frame bounds to avoid any Chromium drawImage quirk
  const cropW = Math.min(vw, Math.max(eyeMeas.eyeWidthPx * 1.55, 40));
  const cropH = Math.min(vh, cropW * (ch / cw));
  const clampedCropW = Math.min(cropW, cropH * (cw / ch));
  const clampedCropH = clampedCropW * (ch / cw);
  const sx = Math.max(0, Math.min(vw - clampedCropW, eyeMeas.boundsPx.cx - clampedCropW * 0.5));
  const sy = Math.max(0, Math.min(vh - clampedCropH, eyeMeas.boundsPx.cy - clampedCropH * 0.5));

  ctx.save();
  ctx.fillStyle = "#141b24";
  ctx.fillRect(0, 0, cw, ch);

  if (mirrored) {
    ctx.translate(cw, 0);
    ctx.scale(-1, 1);
  }

  ctx.drawImage(video, sx, sy, clampedCropW, clampedCropH, 0, 0, cw, ch);

  const toLoupe = (pt) => ({
    x: ((pt.x - sx) / clampedCropW) * cw,
    y: ((pt.y - sy) / clampedCropH) * ch,
  });

  const outer = toLoupe(eyeMeas.outerPx);
  const inner = toLoupe(eyeMeas.innerPx);
  const upper = toLoupe(eyeMeas.upperPx);
  const lower = toLoupe(eyeMeas.lowerPx);
  const iris = toLoupe(eyeMeas.irisPx);
  const irisR = ((eyeMeas.irisWidthPx * 0.5) / clampedCropW) * cw;

  ctx.beginPath();
  ctx.moveTo(outer.x, outer.y);
  ctx.lineTo(inner.x, inner.y);
  ctx.strokeStyle = "rgba(110, 231, 216, 0.55)";
  ctx.lineWidth = 1.2;
  ctx.stroke();

  ctx.fillStyle = "#6ee7d8";
  for (const p of [outer, inner, upper, lower]) {
    ctx.beginPath();
    ctx.arc(p.x, p.y, 2.6, 0, Math.PI * 2);
    ctx.fill();
  }

  ctx.beginPath();
  ctx.arc(iris.x, iris.y, Math.max(3, irisR), 0, Math.PI * 2);
  ctx.strokeStyle = "#facc15";
  ctx.lineWidth = 2;
  ctx.stroke();

  ctx.beginPath();
  ctx.moveTo(iris.x - 7, iris.y);
  ctx.lineTo(iris.x + 7, iris.y);
  ctx.moveTo(iris.x, iris.y - 7);
  ctx.lineTo(iris.x, iris.y + 7);
  ctx.strokeStyle = "#facc15";
  ctx.lineWidth = 1.5;
  ctx.stroke();

  ctx.restore();
}

function drawGuideOval(ctx, w, h) {
  if (!showGuide) return;
  const rx = w * 0.16;
  const ry = h * 0.31;
  ctx.save();
  ctx.beginPath();
  ctx.ellipse(w * 0.5, h * 0.5, rx, ry, 0, 0, Math.PI * 2);
  ctx.setLineDash([8, 8]);
  ctx.strokeStyle = "rgba(255, 255, 255, 0.38)";
  ctx.lineWidth = Math.max(1.5, w / 640);
  ctx.stroke();
  ctx.restore();
}

function drawCompassVector(relDx, relDy, isBlink) {
  const cw = el.vectorCanvas.width;
  const ch = el.vectorCanvas.height;
  vectorCtx.clearRect(0, 0, cw, ch);
  if (isBlink || !Number.isFinite(relDx) || !Number.isFinite(relDy)) return;

  const maxSpan = cw * 0.4;
  const nx = Math.max(-1, Math.min(1, relDx / 0.11));
  const ny = Math.max(-1, Math.min(1, relDy / 0.085));
  const px = cw * 0.5 + nx * maxSpan;
  const py = ch * 0.5 + ny * maxSpan;

  vectorCtx.save();
  vectorCtx.beginPath();
  vectorCtx.moveTo(cw * 0.5, ch * 0.5);
  vectorCtx.lineTo(px, py);
  vectorCtx.strokeStyle = "rgba(15, 118, 110, 0.42)";
  vectorCtx.lineWidth = 3;
  vectorCtx.stroke();

  vectorCtx.beginPath();
  vectorCtx.arc(px, py, 9, 0, Math.PI * 2);
  vectorCtx.fillStyle = "#ffffff";
  vectorCtx.fill();
  vectorCtx.lineWidth = 3;
  vectorCtx.strokeStyle = "#0f766e";
  vectorCtx.stroke();
  vectorCtx.restore();
}

function setActiveCompassTile(code) {
  for (const [k, btn] of dirTiles.entries()) {
    btn.classList.toggle("is-active", k === code);
  }
}

function refreshCalibrationBadges() {
  const required = classifier.getRequiredClasses();
  const total = required.length;
  const count = classifier.calibratedCount();

  for (const [k, btn] of dirTiles.entries()) {
    btn.classList.toggle("is-calibrated", Boolean(classifier.classes[k]));
  }

  const modeLabel = `${activePreset.directions.length}-dir`;
  if (classifier.hasFullCalibration()) {
    el.calibrationStatusChip.textContent = `Calibrated (${count}/${total})`;
    el.calibrationStatusChip.className = "meta-chip is-calibrated";
    el.modeDescription.textContent = `${modeLabel} personalized calibration active (saved locally)`;
  } else if (count >= 4 && classifier.classes.C) {
    el.calibrationStatusChip.textContent = `Partial (${count}/${total})`;
    el.calibrationStatusChip.className = "meta-chip is-calibrated";
    el.modeDescription.textContent = `${modeLabel} · ${count}/${total} calibrated — finish all for best accuracy`;
  } else if (classifier.neutral) {
    el.calibrationStatusChip.textContent = "Centered";
    el.calibrationStatusChip.className = "meta-chip";
    el.modeDescription.textContent = `${modeLabel} raw estimate relative to your Center capture`;
  } else {
    el.calibrationStatusChip.textContent = "Raw";
    el.calibrationStatusChip.className = "meta-chip";
    el.modeDescription.textContent = `${modeLabel} mode · Tap “Set Center” while looking straight ahead`;
  }
}

function updateEdgeTargetCue(code) {
  const cue = el.edgeTargetOverlay;
  if (!code || code === "C" || code === "BLINK") {
    cue.classList.add("hidden");
    return;
  }
  cue.classList.remove("hidden");
  cue.style.top = "";
  cue.style.bottom = "";
  cue.style.left = "";
  cue.style.right = "";
  cue.style.width = "76px";
  cue.style.height = "76px";

  const pad = "14px";
  if (code.includes("N")) cue.style.top = pad;
  if (code.includes("S")) cue.style.bottom = pad;
  if (code.includes("W")) cue.style.left = pad;
  if (code.includes("E")) cue.style.right = pad;

  if (code === "N" || code === "S") {
    cue.style.left = "calc(50% - 80px)";
    cue.style.width = "160px";
    cue.style.height = "26px";
  } else if (code === "W" || code === "E") {
    cue.style.top = "calc(50% - 70px)";
    cue.style.width = "26px";
    cue.style.height = "140px";
  }
}

function updateMetricsUI(raw, smooth, fps) {
  const vw = el.video.videoWidth;
  const vh = el.video.videoHeight;
  el.metricRes.textContent = vw && vh ? `${vw}×${vh}` : "—";
  el.metricFps.textContent = fps > 0 ? `${fps.toFixed(0)} fps` : "—";
  el.metricFps.className =
    "metric-value mono-value " + (fps >= 20 ? "is-good" : fps >= 12 ? "is-warn" : "is-bad");

  if (raw) {
    const irisPx = raw.irisWidthPx;
    el.metricIris.textContent = `${irisPx.toFixed(1)} px`;
    el.metricIris.className =
      "metric-value mono-value " + (irisPx >= 22 ? "is-good" : irisPx >= 14 ? "is-warn" : "is-bad");

    el.metricEar.textContent = smooth.ear.toFixed(3);
    el.metricEar.className =
      "metric-value mono-value " + (blinkActive ? "is-warn" : "is-good");

    el.metricVec.textContent = `${smooth.dx >= 0 ? "+" : ""}${smooth.dx.toFixed(3)}, ${smooth.dy >= 0 ? "+" : ""}${smooth.dy.toFixed(3)}`;

    el.leftEyeMetrics.textContent = `${raw.left.irisWidthPx.toFixed(1)} px · EAR ${raw.left.ear.toFixed(2)}`;
    el.rightEyeMetrics.textContent = `${raw.right.irisWidthPx.toFixed(1)} px · EAR ${raw.right.ear.toFixed(2)}`;

    el.headRollWarning.classList.toggle("hidden", Math.abs(raw.headRollDeg) < 9);
  }
}

function handleCalibrationTick(now, raw) {
  if (!calCapture) return;

  if (calCapture.countdownUntil && now < calCapture.countdownUntil) {
    const left = Math.ceil((calCapture.countdownUntil - now) / 1000);
    el.btnCalCapture.textContent = `Hold steady in ${left}…`;
    el.calCaptureFill.style.width = "0%";
    return;
  }

  if (calCapture.countdownUntil && now >= calCapture.countdownUntil) {
    calCapture.countdownUntil = null;
    calCapture.startMs = now;
    playTone(540, 60, 0.035);
  }

  const elapsed = now - calCapture.startMs;
  const pct = Math.min(100, (elapsed / calCapture.durationMs) * 100);
  el.calCaptureFill.style.width = `${pct}%`;
  el.btnCalCapture.textContent = "Capturing…";

  if (raw) {
    if (calCapture.code === "BLINK" || !blinkActive) {
      calCapture.samples.push({ ...raw });
    }
  }

  if (elapsed >= calCapture.durationMs) {
    const { code, samples } = calCapture;
    calCapture = null;
    el.calCaptureFill.style.width = "0%";
    el.btnCalCapture.disabled = false;
    el.btnCalCapture.textContent = "Capture (~1s)";

    if (samples.length < 5) {
      showBanner(`Not enough clear samples for ${DIRECTION_META[code].label}. Please try again.`, "warn");
      return;
    }

    classifier.recordClass(code, samples);
    if (code === "BLINK") {
      const lim = classifier.getBlinkThreshold();
      el.blinkSlider.value = lim;
      el.blinkValue.textContent = lim.toFixed(2);
    }

    playTone(780, 90, 0.045);
    refreshCalibrationBadges();
    hideBanner();

    if (calIndex < calibrationOrder.length - 1) {
      calIndex++;
      renderCalibrationStep();
      if (calAutoMode) {
        beginCalibrationCapture(true);
      }
    } else {
      const dirsLabel = activePreset.directions.map((d) => DIRECTION_META[d].label).join(", ");
      showBanner(`Calibration complete (${dirsLabel} + BLINK). Try Live view or run a Test Round!`, "info");
      renderCalibrationStep();
    }
  }
}

function handleTestHoldTick(now, raw, cls) {
  if (!testHoldActive) return;

  const elapsed = now - testHoldActive.startMs;
  el.btnTestRecord.textContent = `Recording… ${Math.min(100, Math.round((elapsed / testHoldActive.durationMs) * 100))}%`;

  if (raw && cls && !blinkActive) {
    testHoldActive.samples.push({
      dx: raw.dx,
      dy: raw.dy,
      blendX: raw.blendX,
      blendY: raw.blendY,
      ear: raw.ear,
      irisWidthPx: raw.irisWidthPx,
      headRollDeg: raw.headRollDeg,
      predicted: cls.direction,
      confidence: cls.confidence,
      mode: cls.mode,
    });
  }

  if (elapsed >= testHoldActive.durationMs) {
    const samples = testHoldActive.samples;
    testHoldActive = null;
    el.btnTestRecord.disabled = false;
    el.btnTestRecord.textContent = "Record Hold";

    if (samples.length < 3) {
      showBanner("Hold was blocked by blink or face loss. Please tap Record Hold again.", "warn");
      return;
    }

    const counts = {};
    for (const s of samples) counts[s.predicted] = (counts[s.predicted] || 0) + 1;
    const predicted = Object.entries(counts).sort((a, b) => b[1] - a[1])[0][0];

    const avg = (key) => samples.reduce((acc, s) => acc + s[key], 0) / samples.length;
    const target = testQueue[testIndex];
    const prevTarget = testIndex > 0 ? testQueue[testIndex - 1] : null;
    const correct = predicted === target;

    testTrials.push({
      timestampIso: new Date().toISOString(),
      target,
      prevTarget,
      predicted,
      correct,
      confidence: avg("confidence"),
      mode: samples[0].mode,
      dx: avg("dx"),
      dy: avg("dy"),
      blendX: avg("blendX"),
      blendY: avg("blendY"),
      ear: avg("ear"),
      irisWidthPx: avg("irisWidthPx"),
      headRollDeg: avg("headRollDeg"),
    });

    playTone(correct ? 820 : 320, correct ? 70 : 120, 0.04);
    testIndex++;
    if (testIndex >= testQueue.length) {
      finishTestRound();
    } else {
      renderTestPrompt();
    }
  }
}

function loop() {
  if (!running) return;
  rafId = requestAnimationFrame(loop);

  const vw = el.video.videoWidth;
  const vh = el.video.videoHeight;
  if (!vw || !vh || el.video.readyState < 2) return;

  if (el.overlay.width !== vw || el.overlay.height !== vh) {
    el.overlay.width = vw;
    el.overlay.height = vh;
  }

  if (el.video.currentTime === lastVideoTime) return;
  lastVideoTime = el.video.currentTime;

  const now = performance.now();
  const ts = Math.max(lastTimestampMs + 1, now);
  lastTimestampMs = ts;

  frameTimes.push(now);
  while (frameTimes.length > 1 && now - frameTimes[0] > 1000) {
    frameTimes.shift();
  }
  const fps = frameTimes.length > 1 ? ((frameTimes.length - 1) * 1000) / (now - frameTimes[0]) : 0;

  let result = null;
  try {
    result = faceLandmarker.detectForVideo(el.video, ts);
  } catch (err) {
    console.warn("detectForVideo error:", err);
    return;
  }

  overlayCtx.clearRect(0, 0, vw, vh);
  drawGuideOval(overlayCtx, vw, vh);

  const landmarks = result?.faceLandmarks?.[0];
  const blendshapes = result?.faceBlendshapes?.[0];

  if (!landmarks) {
    latestRawFeature = null;
    latestSmoothFeature = null;
    latestClassification = null;
    el.trackingStateBadge.textContent = "No Face Detected";
    el.trackingStateBadge.className = "state-badge state-warn";
    el.viewportDirText.textContent = "—";
    el.viewportDirSub.textContent = "Position face inside frame";
    el.readoutDir.textContent = "No Face";
    el.readoutDir.className = "readout-dir";
    el.readoutConf.textContent = "Waiting for both eyes";
    el.confidenceFill.style.width = "0%";
    clearLoupe(loupeLeftCtx, el.loupeLeft);
    clearLoupe(loupeRightCtx, el.loupeRight);
    vectorCtx.clearRect(0, 0, el.vectorCanvas.width, el.vectorCanvas.height);
    setActiveCompassTile(null);
    return;
  }

  const raw = extractEyeFeatures(landmarks, blendshapes, vw, vh);
  if (!raw) return;

  const smooth = smoother.push(raw);
  latestRawFeature = raw;
  latestSmoothFeature = smooth;

  drawEyeOverlay(overlayCtx, landmarks, EYE_LANDMARKS.right, raw.right, vw, vh);
  drawEyeOverlay(overlayCtx, landmarks, EYE_LANDMARKS.left, raw.left, vw, vh);
  drawMagnifiedLoupe(loupeLeftCtx, el.loupeLeft, el.video, raw.left, isMirrored);
  drawMagnifiedLoupe(loupeRightCtx, el.loupeRight, el.video, raw.right, isMirrored);

  // Blink gate with hysteresis + recovery pad (prevents post-blink "DOWN" flicker)
  const blinkThresh = classifier.getBlinkThreshold();
  if (!blinkActive && smooth.ear < blinkThresh) {
    blinkActive = true;
  } else if (blinkActive && smooth.ear > blinkThresh + 0.03) {
    blinkActive = false;
    blinkRecoveryUntil = now + 180;
  }
  const inBlinkOrPad = blinkActive || now < blinkRecoveryUntil;

  const cls = classifier.classify(smooth, true);
  latestClassification = cls;

  el.trackingStateBadge.textContent = "Tracking Live";
  el.trackingStateBadge.className = "state-badge state-live";

  if (inBlinkOrPad) {
    el.viewportDirText.textContent = "BLINK";
    el.viewportDirSub.textContent = `EAR ${smooth.ear.toFixed(2)}`;
    el.readoutDir.textContent = "Blink / Closed";
    el.readoutDir.className = "readout-dir is-blink";
    el.readoutConf.textContent = "Filtering blink frames";
    el.confidenceFill.style.width = "0%";
    setActiveCompassTile(null);
  } else {
    const meta = DIRECTION_META[cls.direction];
    const confPct = Math.round(cls.confidence * 100);
    el.viewportDirText.textContent = `${meta.arrow} ${meta.label}`;
    el.viewportDirSub.textContent = `${confPct}% · ${cls.mode}`;
    el.readoutDir.textContent = `${meta.arrow} ${meta.label}`;
    el.readoutDir.className = "readout-dir";
    el.readoutConf.textContent = `${confPct}% confidence (${cls.mode})`;
    el.confidenceFill.style.width = `${confPct}%`;
    setActiveCompassTile(cls.direction);
  }

  drawCompassVector(cls.relDx, cls.relDy, inBlinkOrPad);
  updateMetricsUI(raw, smooth, fps);

  if (testActive && !inBlinkOrPad) {
    const meta = DIRECTION_META[cls.direction];
    el.testLiveGuess.textContent = `Current guess: ${meta.arrow} ${meta.label} (${Math.round(cls.confidence * 100)}%)`;
  } else if (testActive && inBlinkOrPad) {
    el.testLiveGuess.textContent = "Current guess: Blink filtered";
  }

  handleCalibrationTick(now, raw);
  handleTestHoldTick(now, raw, cls);
}

// Mode switching
function switchMode(mode) {
  currentMode = mode;
  for (const btn of el.tabButtons) {
    const active = btn.dataset.mode === mode;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
  }
  el.panelLive.classList.toggle("hidden", mode !== "live");
  el.panelCalibrate.classList.toggle("hidden", mode !== "calibrate");
  el.panelTest.classList.toggle("hidden", mode !== "test");

  for (const tile of dirTiles.values()) tile.classList.remove("is-target");

  if (mode === "calibrate") {
    renderCalibrationStep();
  } else if (mode === "test" && testActive) {
    renderTestPrompt();
  } else {
    updateEdgeTargetCue(null);
  }
}

function renderCalibrationStep() {
  const code = calibrationOrder[calIndex];
  const meta = DIRECTION_META[code];
  const doneMark = classifier.hasClass(code) ? " · Saved ✓" : "";
  el.calProgress.textContent = `Step ${calIndex + 1} of ${calibrationOrder.length}${doneMark}`;
  el.calTargetArrow.textContent = meta.arrow;
  el.calTargetName.textContent = meta.label;
  el.calTargetHint.textContent = meta.hint;

  for (const [k, tile] of dirTiles.entries()) {
    tile.classList.toggle("is-target", k === code);
  }
  updateEdgeTargetCue(code);
}

function beginCalibrationCapture(withCountdown = false) {
  if (!running || !latestRawFeature) {
    showBanner("Face not currently detected. Please center her face before capturing.", "warn");
    return;
  }
  const code = calibrationOrder[calIndex];
  calCapture = {
    code,
    startMs: performance.now(),
    durationMs: 1100,
    samples: [],
    countdownUntil: withCountdown ? performance.now() + 1800 : null,
  };
  el.btnCalCapture.disabled = true;
}

// Test round helpers
function buildTestQueue(directTransitions) {
  const dirs = activePreset.directions;
  const repeats = activePreset.testRepeatsPerDir || 3;
  const pool = [];
  for (let r = 0; r < repeats; r++) {
    pool.push(...dirs);
  }

  const result = [];
  let attempts = 0;
  while (pool.length > 0 && attempts < 240) {
    attempts++;
    const idx = Math.floor(Math.random() * pool.length);
    const candidate = pool[idx];
    const prev = result[result.length - 1];
    if (prev && candidate === prev && pool.some((p) => p !== prev)) {
      continue;
    }
    pool.splice(idx, 1);
    result.push(candidate);
  }
  while (pool.length > 0) result.push(pool.pop());

  if (!directTransitions) {
    const expanded = [];
    for (const d of result) {
      expanded.push("C", d);
    }
    return expanded;
  }
  return result;
}

function startTestRound() {
  testQueue = buildTestQueue(el.chkDirectTransitions.checked);
  testIndex = 0;
  testTrials = [];
  testActive = true;
  testHoldActive = null;

  el.testIdleBox.classList.add("hidden");
  el.testResultBox.classList.add("hidden");
  el.testActiveBox.classList.remove("hidden");
  renderTestPrompt();
}

function renderTestPrompt() {
  const code = testQueue[testIndex];
  const meta = DIRECTION_META[code];
  const correctSoFar = testTrials.filter((t) => t.correct).length;

  el.testProgress.textContent = `Prompt ${testIndex + 1} of ${testQueue.length}`;
  el.testScoreLive.textContent = `${correctSoFar} / ${testTrials.length}`;
  el.testTargetArrow.textContent = meta.arrow;
  el.testTargetName.textContent = code === "C" ? "Look CENTER" : `Look ${meta.label}`;

  for (const [k, tile] of dirTiles.entries()) {
    tile.classList.toggle("is-target", k === code);
  }
  updateEdgeTargetCue(code);
}

function finishTestRound() {
  testActive = false;
  testHoldActive = null;
  for (const tile of dirTiles.values()) tile.classList.remove("is-target");
  updateEdgeTargetCue(null);

  el.testActiveBox.classList.add("hidden");
  el.testIdleBox.classList.remove("hidden");
  el.btnStartTest.textContent = "Run Another Test";

  if (testTrials.length === 0) return;

  const total = testTrials.length;
  const correct = testTrials.filter((t) => t.correct).length;
  const pct = Math.round((correct / total) * 100);

  el.testAccuracyBig.textContent = `${pct}%`;
  el.testSummaryText.textContent = `${correct} / ${total} matched (${activePreset.directions.length}-dir)`;

  const dirs = activePreset.directions;
  const stats = {};
  for (const d of dirs) stats[d] = { hit: 0, total: 0 };
  for (const t of testTrials) {
    if (!stats[t.target]) stats[t.target] = { hit: 0, total: 0 };
    stats[t.target].total++;
    if (t.correct) stats[t.target].hit++;
  }

  const weak = [];
  el.testPerDirGrid.innerHTML = "";
  for (const d of dirs) {
    const s = stats[d];
    const cell = document.createElement("div");
    let cls = "per-dir-cell";
    if (s.total > 0) {
      const r = s.hit / s.total;
      cls += r === 1 ? " is-pass" : r >= 0.5 ? " is-mid" : " is-fail";
      if (r < 1) weak.push(DIRECTION_META[d].label);
    }
    cell.className = cls;
    cell.innerHTML = `<strong>${DIRECTION_META[d].label}</strong><span>${s.hit}/${s.total}</span>`;
    el.testPerDirGrid.appendChild(cell);
  }

  el.testWeakestText.textContent =
    weak.length === 0
      ? "All tested directions matched cleanly!"
      : `Needs attention: ${weak.join(", ")}`;

  el.testResultBox.classList.remove("hidden");
}

function downloadFile(content, filename, mime) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

// Event Listeners
el.btnCameraToggle.addEventListener("click", () => {
  if (stream) stopCamera();
  else startCamera(el.cameraSelect.value || null);
});

el.resPreset.addEventListener("change", () => {
  if (stream) startCamera(el.cameraSelect.value || null);
});

el.cameraSelect.addEventListener("change", () => {
  if (stream) startCamera(el.cameraSelect.value);
});

el.modelSelect.addEventListener("change", () => {
  applyDirectionPreset(el.modelSelect.value, true);
});

el.zoomSlider.addEventListener("input", async () => {
  const val = Number(el.zoomSlider.value);
  el.zoomValue.textContent = `${val.toFixed(1)}×`;
  if (videoTrack && videoTrack.applyConstraints) {
    try {
      await videoTrack.applyConstraints({ advanced: [{ zoom: val }] });
    } catch (err) {
      console.warn("Zoom constraint update failed:", err);
    }
  }
});

el.btnMirror.addEventListener("click", () => {
  isMirrored = !isMirrored;
  el.videoStage.classList.toggle("is-mirrored", isMirrored);
  el.btnMirror.setAttribute("aria-pressed", String(isMirrored));
  el.btnMirror.textContent = isMirrored ? "Mirrored" : "Unmirrored";
  el.loupeLeftTitle.innerHTML = isMirrored
    ? 'Her Left Eye <span class="loupe-side">(screen left)</span>'
    : 'Her Left Eye <span class="loupe-side">(raw camera)</span>';
  el.loupeRightTitle.innerHTML = isMirrored
    ? 'Her Right Eye <span class="loupe-side">(screen right)</span>'
    : 'Her Right Eye <span class="loupe-side">(raw camera)</span>';
});

el.btnGuide.addEventListener("click", () => {
  showGuide = !showGuide;
  el.btnGuide.setAttribute("aria-pressed", String(showGuide));
});

el.btnAudio.addEventListener("click", () => {
  audioEnabled = !audioEnabled;
  el.btnAudio.setAttribute("aria-pressed", String(audioEnabled));
  el.btnAudio.textContent = audioEnabled ? "Sound: On" : "Sound: Off";
});

el.btnWakeLock.addEventListener("click", async () => {
  if (!("wakeLock" in navigator)) {
    showBanner("Screen Wake Lock is not supported in this browser.", "warn");
    return;
  }
  try {
    if (wakeLockSentinel) {
      await wakeLockSentinel.release();
      wakeLockSentinel = null;
      el.btnWakeLock.setAttribute("aria-pressed", "false");
      el.btnWakeLock.textContent = "Keep Awake";
    } else {
      wakeLockSentinel = await navigator.wakeLock.request("screen");
      el.btnWakeLock.setAttribute("aria-pressed", "true");
      el.btnWakeLock.textContent = "Awake: On";
      wakeLockSentinel.addEventListener("release", () => {
        wakeLockSentinel = null;
        el.btnWakeLock.setAttribute("aria-pressed", "false");
        el.btnWakeLock.textContent = "Keep Awake";
      });
    }
  } catch (err) {
    showBanner(`Could not keep screen awake: ${err.message}`, "warn");
  }
});

// Tuning sliders
el.smoothingSlider.addEventListener("input", () => {
  const v = Number(el.smoothingSlider.value);
  smoother.setAlpha(v);
  el.smoothingValue.textContent = v.toFixed(2);
});

el.deadzoneSlider.addEventListener("input", () => {
  const v = Number(el.deadzoneSlider.value);
  classifier.deadzone = v;
  el.deadzoneValue.textContent = v.toFixed(3);
});

el.blinkSlider.addEventListener("input", () => {
  const v = Number(el.blinkSlider.value);
  classifier.manualBlinkLimit = v;
  el.blinkValue.textContent = v.toFixed(2);
  classifier.save();
});

// Tabs
for (const btn of el.tabButtons) {
  btn.addEventListener("click", () => switchMode(btn.dataset.mode));
}

// Compass tile taps: jump directly to re-capture that active direction
for (const [code, tile] of dirTiles.entries()) {
  tile.addEventListener("click", () => {
    const idx = calibrationOrder.indexOf(code);
    if (idx < 0) return;
    calIndex = idx;
    if (currentMode !== "calibrate") switchMode("calibrate");
    else renderCalibrationStep();
  });
}

// Live controls
el.btnSetCenter.addEventListener("click", () => {
  if (!latestRawFeature) return;
  classifier.setNeutralFromSample(latestRawFeature);
  playTone(660, 70, 0.04);
  refreshCalibrationBadges();
  const dirsLabel = activePreset.directions.map((d) => DIRECTION_META[d].label).join(", ");
  showBanner(`Neutral center set. Try looking ${dirsLabel} to check responsiveness.`, "info");
});

el.btnGoCalibrate.addEventListener("click", () => switchMode("calibrate"));

function handleResetCalibration() {
  classifier.reset(false);
  calIndex = 0;
  refreshCalibrationBadges();
  if (currentMode === "calibrate") renderCalibrationStep();
  showBanner("Calibration cleared from this tablet.", "info");
}

el.btnResetCal.addEventListener("click", handleResetCalibration);
el.btnCalReset.addEventListener("click", handleResetCalibration);

// Calibration controls
el.btnCalAuto.addEventListener("click", () => {
  calAutoMode = !calAutoMode;
  el.btnCalAuto.setAttribute("aria-pressed", String(calAutoMode));
  el.btnCalAuto.textContent = calAutoMode ? "Auto 2s: On" : "Auto 2s: Off";
});

el.btnCalCapture.addEventListener("click", () => beginCalibrationCapture(false));

el.btnCalSkip.addEventListener("click", () => {
  calCapture = null;
  el.calCaptureFill.style.width = "0%";
  el.btnCalCapture.disabled = !running;
  el.btnCalCapture.textContent = "Capture (~1s)";
  calIndex = (calIndex + 1) % calibrationOrder.length;
  renderCalibrationStep();
});

el.btnCalBack.addEventListener("click", () => {
  calCapture = null;
  el.calCaptureFill.style.width = "0%";
  el.btnCalCapture.disabled = !running;
  el.btnCalCapture.textContent = "Capture (~1s)";
  calIndex = (calIndex - 1 + calibrationOrder.length) % calibrationOrder.length;
  renderCalibrationStep();
});

// Test Round controls
el.btnStartTest.addEventListener("click", startTestRound);

el.btnTestRecord.addEventListener("click", () => {
  if (!running || !latestRawFeature) {
    showBanner("Face not detected. Please center her face before recording.", "warn");
    return;
  }
  testHoldActive = {
    startMs: performance.now(),
    durationMs: 750,
    samples: [],
  };
  el.btnTestRecord.disabled = true;
});

el.btnTestStop.addEventListener("click", finishTestRound);

el.btnExportCsv.addEventListener("click", () => {
  const csv = buildCsvExport(testTrials, activePresetId);
  downloadFile(
    csv,
    `nayan-${activePresetId}-test-${new Date().toISOString().slice(0, 10)}.csv`,
    "text/csv;charset=utf-8"
  );
});

el.btnExportJson.addEventListener("click", () => {
  const payload = {
    app: "Project NAYAN — Phase 1",
    model: activePresetId,
    activeDirections: activePreset.directions,
    exportedAt: new Date().toISOString(),
    deviceHint: "Samsung Galaxy Tab S9 FE+",
    streamResolution: `${el.video.videoWidth}x${el.video.videoHeight}`,
    delegate: activeDelegate,
    blinkEarLimit: classifier.getBlinkThreshold(),
    calibratedClasses: classifier.classes,
    trials: testTrials,
  };
  downloadFile(
    JSON.stringify(payload, null, 2),
    `nayan-${activePresetId}-test-${new Date().toISOString().slice(0, 10)}.json`,
    "application/json"
  );
});

// Init defaults
el.videoStage.classList.add("is-mirrored");
el.blinkSlider.value = classifier.getBlinkThreshold();
el.blinkValue.textContent = classifier.getBlinkThreshold().toFixed(2);
clearLoupe(loupeLeftCtx, el.loupeLeft);
clearLoupe(loupeRightCtx, el.loupeRight);
applyDirectionPreset(activePresetId, false);
checkSecureContext();
