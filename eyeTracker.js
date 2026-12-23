/**
 * Project NAYAN — Phase 1 Eye Feature Extraction & Modular Direction Classifier
 *
 * Coordinate convention (user perspective, matching a mirrored preview):
 *   x < 0 => LEFT  (W, her left)     x > 0 => RIGHT (E, her right)
 *   y < 0 => UP    (N, upward)       y > 0 => DOWN  (S, downward)
 *
 * Modular direction architecture:
 *   Default model uses 4 cardinal directions (UP, RIGHT, DOWN, LEFT) for
 *   maximum reliability against downward-eyelid occlusion. Additional
 *   directions (such as diagonals NE, SE, SW, NW or a 6-direction layout)
 *   can be enabled via DIRECTION_PRESETS or passed as a custom direction array.
 *
 * All video stays in browser memory. Only compact numeric calibration stats
 * are optionally stored in localStorage.
 */

/**
 * Canonical direction registry. Each entry defines its angle (in degrees,
 * screen coordinates: 0° = RIGHT, +90° = DOWN, -90° = UP, ±180° = LEFT),
 * caregiver-facing label, arrow glyph, and calibration instruction.
 */
export const DIRECTION_META = {
  C:     { code: "C",     arrow: "•", label: "CENTER", short: "Center",     shortCode: "C",  angleDeg: null, hint: "Look comfortably straight ahead at the center." },
  N:     { code: "N",     arrow: "↑", label: "UP",     short: "Up",         shortCode: "N",  angleDeg: -90,  hint: "Look upward toward the top edge." },
  NE:    { code: "NE",    arrow: "↗", label: "UP-RIGHT", short: "Up-Right", shortCode: "NE", angleDeg: -45,  hint: "Look up and to her right." },
  E:     { code: "E",     arrow: "→", label: "RIGHT",  short: "Right",      shortCode: "E",  angleDeg: 0,    hint: "Look to her right (screen right when mirrored)." },
  SE:    { code: "SE",    arrow: "↘", label: "DOWN-RIGHT", short: "Down-Right", shortCode: "SE", angleDeg: 45, hint: "Look down and to her right." },
  S:     { code: "S",     arrow: "↓", label: "DOWN",   short: "Down",       shortCode: "S",  angleDeg: 90,   hint: "Look downward toward the bottom edge." },
  SW:    { code: "SW",    arrow: "↙", label: "DOWN-LEFT", short: "Down-Left", shortCode: "SW", angleDeg: 135, hint: "Look down and to her left." },
  W:     { code: "W",     arrow: "←", label: "LEFT",   short: "Left",       shortCode: "W",  angleDeg: 180,  hint: "Look to her left (screen left when mirrored)." },
  NW:    { code: "NW",    arrow: "↖", label: "UP-LEFT", short: "Up-Left",   shortCode: "NW", angleDeg: -135, hint: "Look up and to her left." },
  BLINK: { code: "BLINK", arrow: "◡", label: "BLINK",  short: "Closed eyes", shortCode: "B", angleDeg: null, hint: "Gently close both eyes during capture." },
};

/**
 * Reusable direction presets.
 * Add your own preset here (e.g., a 6-direction chart matching her colour board)
 * and pass its key or directions array to GazeClassifier.setActiveDirections().
 */
export const DIRECTION_PRESETS = {
  cardinal4: {
    id: "cardinal4",
    name: "4-Direction (Recommended)",
    description: "UP, RIGHT, DOWN, LEFT — widest separation and highest reliability",
    directions: ["N", "E", "S", "W"],
    testRepeatsPerDir: 3, // 12 total prompts
  },
  compass8: {
    id: "compass8",
    name: "8-Direction (With Diagonals)",
    description: "Adds NE, SE, SW, NW — experimental; downward diagonals may overlap",
    directions: ["N", "NE", "E", "SE", "S", "SW", "W", "NW"],
    testRepeatsPerDir: 2, // 16 total prompts
  },
};

export const DEFAULT_PRESET_ID = "cardinal4";
export const DIRECTIONS_4 = DIRECTION_PRESETS.cardinal4.directions;
export const DIRECTIONS_8 = DIRECTION_PRESETS.compass8.directions;

/**
 * Builds the ordered calibration step list for any active direction list.
 */
export function buildCalibrationOrder(directions = DIRECTIONS_4, includeBlink = true) {
  const order = ["C", ...directions];
  if (includeBlink) order.push("BLINK");
  return order;
}

/**
 * Resolves a preset id or custom direction code array into a validated list.
 */
export function resolveDirectionList(presetOrList) {
  if (typeof presetOrList === "string" && DIRECTION_PRESETS[presetOrList]) {
    return [...DIRECTION_PRESETS[presetOrList].directions];
  }
  if (Array.isArray(presetOrList)) {
    const valid = presetOrList.filter((d) => DIRECTION_META[d] && DIRECTION_META[d].angleDeg !== null);
    if (valid.length >= 2) return [...new Set(valid)];
  }
  return [...DIRECTIONS_4];
}

/**
 * MediaPipe FaceLandmarker 478-point indices (unmirrored anatomical convention).
 * On an unmirrored front-camera frame facing the subject:
 *   - Subject's right eye appears on the image's left side (smaller x).
 *   - Subject's left eye appears on the image's right side (larger x).
 */
export const EYE_LANDMARKS = {
  right: {
    outer: 33,
    inner: 133,
    upper: 159,
    lower: 145,
    irisCenter: 468,
    irisRim: [469, 470, 471, 472],
    contour: [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7],
  },
  left: {
    inner: 362,
    outer: 263,
    upper: 386,
    lower: 374,
    irisCenter: 473,
    irisRim: [474, 475, 476, 477],
    contour: [362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382],
  },
};

const STORAGE_KEY = "nayan_phase1_calibration_v2";
const LEGACY_STORAGE_KEY = "nayan_phase1_calibration_v1";
const BLEND_SCALE = 0.14; // Keeps ARKit blendshapes roughly aligned with iris-ratio magnitude

function dist2D(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function angularDiffDeg(a, b) {
  let diff = Math.abs(a - b) % 360;
  if (diff > 180) diff = 360 - diff;
  return diff;
}

/**
 * Extracts roll-invariant normalized iris vector, EAR, and actual iris pixel width
 * for a single eye in video pixel coordinates (so aspect ratio never distorts geometry).
 */
function measureSingleEye(landmarks, eyeDef, videoW, videoH) {
  const px = (idx) => ({
    x: landmarks[idx].x * videoW,
    y: landmarks[idx].y * videoH,
  });

  // Always orient axis left-to-right in unmirrored image space (outer→inner for right eye, inner→outer for left eye)
  const isRightEye = eyeDef === EYE_LANDMARKS.right;
  const pLeftImg = px(isRightEye ? eyeDef.outer : eyeDef.inner);
  const pRightImg = px(isRightEye ? eyeDef.inner : eyeDef.outer);
  const pUpper = px(eyeDef.upper);
  const pLower = px(eyeDef.lower);
  const pIris = px(eyeDef.irisCenter);

  const ax = pRightImg.x - pLeftImg.x;
  const ay = pRightImg.y - pLeftImg.y;
  const eyeWidth = Math.hypot(ax, ay);
  if (eyeWidth < 1e-3) {
    return null;
  }

  // Unit vector along eye corner baseline (points toward subject's left / LEFT in unmirrored image)
  const ux = ax / eyeWidth;
  const uy = ay / eyeWidth;
  // Perpendicular unit vector pointing downward (DOWN) in image coordinates
  const nx = -uy;
  const ny = ux;

  const mx = (pLeftImg.x + pRightImg.x) * 0.5;
  const my = (pLeftImg.y + pRightImg.y) * 0.5;
  const ox = pIris.x - mx;
  const oy = pIris.y - my;

  // Negate horizontal so user-perspective x<0 is LEFT (W) and x>0 is RIGHT (E)
  const dx = -((ox * ux + oy * uy) / eyeWidth);
  const dy = (ox * nx + oy * ny) / eyeWidth;

  // Vertical eyelid opening divided by corner width (stable denominator)
  const lidOpen = Math.abs((pLower.x - pUpper.x) * nx + (pLower.y - pUpper.y) * ny);
  const ear = lidOpen / eyeWidth;

  // Actual iris diameter in video pixels from the 4 rim landmarks
  const rim = eyeDef.irisRim.map(px);
  const dHoriz = dist2D(rim[0], rim[2]);
  const dVert = dist2D(rim[1], rim[3]);
  const irisWidthPx = (dHoriz + dVert) * 0.5;

  const contourPx = eyeDef.contour.map(px);
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const pt of contourPx) {
    if (pt.x < minX) minX = pt.x;
    if (pt.x > maxX) maxX = pt.x;
    if (pt.y < minY) minY = pt.y;
    if (pt.y > maxY) maxY = pt.y;
  }

  return {
    dx,
    dy,
    ear,
    eyeWidthPx: eyeWidth,
    irisWidthPx,
    irisPx: pIris,
    rimPx: rim,
    outerPx: px(eyeDef.outer),
    innerPx: px(eyeDef.inner),
    upperPx: pUpper,
    lowerPx: pLower,
    boundsPx: {
      cx: (minX + maxX) * 0.5,
      cy: (minY + maxY) * 0.5,
      w: maxX - minX,
      h: maxY - minY,
    },
  };
}

function readBlendshapeMap(blendshapes) {
  const map = {};
  if (!blendshapes || !blendshapes.categories) return map;
  for (const cat of blendshapes.categories) {
    map[cat.categoryName] = cat.score;
  }
  return map;
}

/**
 * Extracts combined binocular eye features from one MediaPipe FaceLandmarker result.
 */
export function extractEyeFeatures(landmarks, blendshapes, videoW, videoH) {
  if (!landmarks || landmarks.length < 478) return null;

  const right = measureSingleEye(landmarks, EYE_LANDMARKS.right, videoW, videoH);
  const left = measureSingleEye(landmarks, EYE_LANDMARKS.left, videoW, videoH);
  if (!right || !left) return null;

  // Roll angle of head based on outer eye corners (unmirrored image)
  const rOut = right.outerPx;
  const lOut = left.outerPx;
  const headRollDeg = (Math.atan2(lOut.y - rOut.y, lOut.x - rOut.x) * 180) / Math.PI;

  const dx = (right.dx + left.dx) * 0.5;
  const dy = (right.dy + left.dy) * 0.5;
  const ear = (right.ear + left.ear) * 0.5;
  const irisWidthPx = (right.irisWidthPx + left.irisWidthPx) * 0.5;

  const bs = readBlendshapeMap(blendshapes);
  const hasBlend =
    bs.eyeLookOutRight !== undefined &&
    bs.eyeLookInRight !== undefined &&
    bs.eyeLookOutLeft !== undefined &&
    bs.eyeLookInLeft !== undefined;

  let blendX = 0;
  let blendY = 0;
  let blendBlink = 0;

  if (hasBlend) {
    // RIGHT (+): subject's right eye looks OUT, left eye looks IN
    const bxR = bs.eyeLookOutRight - bs.eyeLookInRight;
    const bxL = bs.eyeLookInLeft - bs.eyeLookOutLeft;
    blendX = (bxR + bxL) * 0.5;

    // DOWN (+): looking DOWN minus UP
    const byR = (bs.eyeLookDownRight || 0) - (bs.eyeLookUpRight || 0);
    const byL = (bs.eyeLookDownLeft || 0) - (bs.eyeLookUpLeft || 0);
    blendY = (byR + byL) * 0.5;

    blendBlink = ((bs.eyeBlinkRight || 0) + (bs.eyeBlinkLeft || 0)) * 0.5;
  }

  return {
    dx,
    dy,
    ear,
    blendX,
    blendY,
    blendBlink,
    hasBlend,
    irisWidthPx,
    headRollDeg,
    right,
    left,
  };
}

/**
 * Exponential moving average smoother for stable real-time display.
 */
export class FeatureSmoother {
  constructor(alpha = 0.45) {
    this.alpha = alpha;
    this.state = null;
  }

  setAlpha(alpha) {
    this.alpha = Math.min(0.95, Math.max(0.05, alpha));
  }

  reset() {
    this.state = null;
  }

  push(raw) {
    if (!raw) return null;
    if (!this.state) {
      this.state = {
        dx: raw.dx,
        dy: raw.dy,
        ear: raw.ear,
        blendX: raw.blendX,
        blendY: raw.blendY,
        blendBlink: raw.blendBlink,
      };
    } else {
      const a = this.alpha;
      const b = 1 - a;
      this.state.dx = a * raw.dx + b * this.state.dx;
      this.state.dy = a * raw.dy + b * this.state.dy;
      this.state.ear = a * raw.ear + b * this.state.ear;
      this.state.blendX = a * raw.blendX + b * this.state.blendX;
      this.state.blendY = a * raw.blendY + b * this.state.blendY;
      this.state.blendBlink = a * raw.blendBlink + b * this.state.blendBlink;
    }

    return {
      ...raw,
      dx: this.state.dx,
      dy: this.state.dy,
      ear: this.state.ear,
      blendX: this.state.blendX,
      blendY: this.state.blendY,
      blendBlink: this.state.blendBlink,
    };
  }
}

function vectorize(f) {
  return [f.dx, f.dy, f.blendX * BLEND_SCALE, f.blendY * BLEND_SCALE];
}

function computeStats(samples) {
  const dim = 4;
  const mean = [0, 0, 0, 0];
  const variance = [0, 0, 0, 0];
  const n = samples.length;
  for (const s of samples) {
    const v = vectorize(s);
    for (let i = 0; i < dim; i++) mean[i] += v[i];
  }
  for (let i = 0; i < dim; i++) mean[i] /= n;

  for (const s of samples) {
    const v = vectorize(s);
    for (let i = 0; i < dim; i++) {
      const d = v[i] - mean[i];
      variance[i] += d * d;
    }
  }
  for (let i = 0; i < dim; i++) variance[i] /= Math.max(1, n - 1);

  const earMean = samples.reduce((acc, s) => acc + s.ear, 0) / n;
  return { count: n, mean, variance, earMean };
}

/**
 * Manages neutral baseline, per-direction personal calibration, blink threshold,
 * and direction classification for any configured subset of directions.
 *
 * By default, activeDirections is ["N", "E", "S", "W"] (UP, RIGHT, DOWN, LEFT).
 * Saved class statistics are keyed by direction code, so switching between
 * 4-direction and 8-direction (or custom layouts) preserves previously captured points.
 */
export class GazeClassifier {
  constructor(initialDirections = DIRECTIONS_4) {
    this.activeDirections = resolveDirectionList(initialDirections);
    this.neutral = null;      // { dx, dy, blendX, blendY, ear }
    this.classes = {};        // { C: stats, N: stats, E: stats, S: stats, W: stats, ... }
    this.blinkEar = null;     // { closedEar, openEar, threshold }
    this.deadzone = 0.035;
    this.manualBlinkLimit = 0.17;
    this.load();
  }

  getActiveDirections() {
    return [...this.activeDirections];
  }

  setActiveDirections(presetOrList) {
    this.activeDirections = resolveDirectionList(presetOrList);
  }

  getRequiredClasses() {
    return ["C", ...this.activeDirections];
  }

  hasFullCalibration() {
    return this.getRequiredClasses().every((k) => Boolean(this.classes[k]));
  }

  calibratedCount() {
    return this.getRequiredClasses().filter((k) => Boolean(this.classes[k])).length;
  }

  hasClass(code) {
    return code === "BLINK" ? Boolean(this.blinkEar) : Boolean(this.classes[code]);
  }

  setNeutralFromSample(f) {
    this.neutral = {
      dx: f.dx,
      dy: f.dy,
      blendX: f.blendX,
      blendY: f.blendY,
      ear: f.ear,
    };
    this.save();
  }

  recordClass(code, samples) {
    if (!samples || samples.length === 0) return;

    if (code === "BLINK") {
      const closedEar = samples.reduce((acc, s) => acc + s.ear, 0) / samples.length;
      const openEar = this.classes.C?.earMean ?? this.neutral?.ear ?? 0.28;
      // Sit ~42% of the way from closed to open so partial downward gaze stays distinct
      const threshold = Math.max(0.08, Math.min(0.28, closedEar + (openEar - closedEar) * 0.42));
      this.blinkEar = { closedEar, openEar, threshold };
      this.manualBlinkLimit = Number(threshold.toFixed(2));
      this.save();
      return;
    }

    const stats = computeStats(samples);
    this.classes[code] = stats;
    if (code === "C") {
      this.neutral = {
        dx: stats.mean[0],
        dy: stats.mean[1],
        blendX: stats.mean[2] / BLEND_SCALE,
        blendY: stats.mean[3] / BLEND_SCALE,
        ear: stats.earMean,
      };
      if (this.blinkEar) {
        const closed = this.blinkEar.closedEar;
        const open = stats.earMean;
        this.blinkEar.openEar = open;
        this.blinkEar.threshold = Math.max(0.08, Math.min(0.28, closed + (open - closed) * 0.42));
      }
    }
    this.save();
  }

  reset(onlyActive = false) {
    if (onlyActive) {
      for (const k of this.getRequiredClasses()) {
        delete this.classes[k];
      }
      this.neutral = null;
      this.blinkEar = null;
      this.save();
      return;
    }
    this.neutral = null;
    this.classes = {};
    this.blinkEar = null;
    try {
      localStorage.removeItem(STORAGE_KEY);
      localStorage.removeItem(LEGACY_STORAGE_KEY);
    } catch {
      // Ignore storage errors (private mode, etc.)
    }
  }

  getBlinkThreshold() {
    return this.manualBlinkLimit;
  }

  /**
   * Computes compass-plot relative vector (roughly centered around 0,0).
   */
  getRelativeVector(f) {
    const cx = this.classes.C ? this.classes.C.mean[0] : (this.neutral ? this.neutral.dx : 0);
    const cy = this.classes.C ? this.classes.C.mean[1] : (this.neutral ? this.neutral.dy : 0);
    return {
      relDx: f.dx - cx,
      relDy: f.dy - cy,
    };
  }

  /**
   * Estimates discrete direction strictly from the active direction set (+ Center).
   * Works cleanly for 4-direction, 8-direction, or any custom angle layout.
   */
  classify(f, useCalibrated = true) {
    const { relDx, relDy } = this.getRelativeVector(f);
    const activeCalKeys = this.getRequiredClasses().filter((k) => Boolean(this.classes[k]));
    const minCalRequired = Math.min(3, this.activeDirections.length);

    // Personalized variance-weighted prototype matching once Center + active dirs are recorded
    if (useCalibrated && this.classes.C && activeCalKeys.length >= minCalRequired + 1) {
      const v = vectorize(f);
      // Regularization floors prevent overly narrow variance on tiny samples from exploding
      const floor = [0.0005, 0.0004, 0.0009, 0.0008];
      // Slight extra weight on geometric iris position; blendY strongly supports DOWN vs CENTER
      const axisWeight = [1.35, 1.35, 0.75, 1.0];

      const scored = [];
      for (const code of activeCalKeys) {
        const cls = this.classes[code];
        let sum = 0;
        for (let i = 0; i < 4; i++) {
          const diff = v[i] - cls.mean[i];
          const denom = Math.max(cls.variance[i], floor[i]);
          sum += axisWeight[i] * ((diff * diff) / denom);
        }
        scored.push({ code, dist: Math.sqrt(sum) });
      }

      scored.sort((a, b) => a.dist - b.dist);
      const best = scored[0];
      const second = scored[1] || { dist: best.dist + 1 };

      const inv1 = Math.exp(-best.dist * 0.55);
      const inv2 = Math.exp(-second.dist * 0.55);
      const totalExp = scored.reduce((acc, s) => acc + Math.exp(-s.dist * 0.55), 0);
      const confidence = totalExp > 0 ? inv1 / totalExp : 0;
      const margin = inv2 > 0 ? 1 - inv2 / Math.max(inv1, 1e-9) : 1;

      return {
        direction: best.code,
        confidence,
        margin: Math.max(0, Math.min(1, margin)),
        mode: "calibrated",
        relDx,
        relDy,
        distance: best.dist,
      };
    }

    // Raw uncalibrated angular fallback — automatically adapts to ANY active direction list!
    // Combines geometric iris shift with blendshape vertical assist for downward gaze.
    const adjDx = relDx + (f.blendX - (this.neutral?.blendX || 0)) * BLEND_SCALE * 0.4;
    const adjDy = relDy + (f.blendY - (this.neutral?.blendY || 0)) * BLEND_SCALE * 0.65;
    const mag = Math.hypot(adjDx, adjDy);

    if (mag < this.deadzone) {
      return {
        direction: "C",
        confidence: Math.max(0.2, 1 - mag / Math.max(this.deadzone, 1e-4)),
        margin: 0.5,
        mode: "raw",
        relDx: adjDx,
        relDy: adjDy,
      };
    }

    // Find closest configured direction angle (gives 90° sectors for 4-dir, 45° for 8-dir, etc.)
    const angleDeg = (Math.atan2(adjDy, adjDx) * 180) / Math.PI;
    const candidates = this.activeDirections
      .map((code) => ({
        code,
        diff: angularDiffDeg(angleDeg, DIRECTION_META[code].angleDeg),
      }))
      .sort((a, b) => a.diff - b.diff);

    const best = candidates[0];
    const second = candidates[1] || { diff: 180 };
    const halfSector = Math.max(10, (best.diff + second.diff) * 0.5);
    const angleFactor = Math.max(0, 1 - best.diff / halfSector);
    const magFactor = Math.min(1, (mag - this.deadzone) / (this.deadzone * 1.4));
    const confidence = Math.max(0.15, Math.min(0.98, 0.45 + 0.35 * magFactor + 0.2 * angleFactor));

    return {
      direction: best.code,
      confidence,
      margin: angleFactor,
      mode: "raw",
      relDx: adjDx,
      relDy: adjDy,
    };
  }

  save() {
    try {
      const payload = {
        neutral: this.neutral,
        classes: this.classes,
        blinkEar: this.blinkEar,
        manualBlinkLimit: this.manualBlinkLimit,
      };
      localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
    } catch {
      // Ignore storage quota or private mode failures
    }
  }

  load() {
    try {
      // Reuse legacy v1 calibration stats cleanly if present (all keyed by C/N/E/S/W/...)
      const raw = localStorage.getItem(STORAGE_KEY) || localStorage.getItem(LEGACY_STORAGE_KEY);
      if (!raw) return;
      const parsed = JSON.parse(raw);
      if (parsed && typeof parsed === "object") {
        this.neutral = parsed.neutral || null;
        this.classes = parsed.classes || {};
        this.blinkEar = parsed.blinkEar || null;
        if (typeof parsed.manualBlinkLimit === "number") {
          this.manualBlinkLimit = parsed.manualBlinkLimit;
        }
      }
    } catch {
      // Corrupt saved state; start clean
    }
  }
}

/**
 * Formats numeric test records as CSV (contains NO images or video).
 */
export function buildCsvExport(trials, presetId = DEFAULT_PRESET_ID) {
  const header = [
    "trial",
    "model",
    "timestamp_iso",
    "target",
    "target_label",
    "prev_target",
    "predicted",
    "predicted_label",
    "correct",
    "confidence",
    "mode",
    "dx",
    "dy",
    "blendX",
    "blendY",
    "ear",
    "iris_width_px",
    "head_roll_deg",
  ];
  const rows = trials.map((t, i) => [
    i + 1,
    presetId,
    t.timestampIso,
    t.target,
    DIRECTION_META[t.target]?.label || t.target,
    t.prevTarget || "",
    t.predicted,
    DIRECTION_META[t.predicted]?.label || t.predicted,
    t.correct ? 1 : 0,
    t.confidence.toFixed(3),
    t.mode,
    t.dx.toFixed(5),
    t.dy.toFixed(5),
    t.blendX.toFixed(4),
    t.blendY.toFixed(4),
    t.ear.toFixed(4),
    t.irisWidthPx.toFixed(1),
    t.headRollDeg.toFixed(1),
  ]);
  return [header.join(","), ...rows.map((r) => r.join(","))].join("\n");
}
