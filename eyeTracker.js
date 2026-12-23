/**
 * Project NAYAN — Phase 1 Eye Feature Extraction & Personal Classifier
 *
 * Coordinate convention (user perspective, matching a mirrored preview):
 *   x < 0 => West  (her left)     x > 0 => East  (her right)
 *   y < 0 => North (up)           y > 0 => South (down)
 *
 * All video stays in browser memory. Only compact numeric calibration stats
 * are optionally stored in localStorage.
 */

export const DIRECTIONS_8 = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
export const CALIBRATION_ORDER = ["C", "N", "NE", "E", "SE", "S", "SW", "W", "NW", "BLINK"];

export const DIRECTION_META = {
  C:     { code: "C",     arrow: "•", label: "Center",     short: "Center",     hint: "Look comfortably straight ahead at the center." },
  N:     { code: "N",     arrow: "↑", label: "North",      short: "Up",         hint: "Look upward (toward the top edge)." },
  NE:    { code: "NE",    arrow: "↗", label: "Northeast",  short: "Up-Right",   hint: "Look up and to her right." },
  E:     { code: "E",     arrow: "→", label: "East",       short: "Right",      hint: "Look to her right (screen right when mirrored)." },
  SE:    { code: "SE",    arrow: "↘", label: "Southeast",  short: "Down-Right", hint: "Look down and to her right." },
  S:     { code: "S",     arrow: "↓", label: "South",      short: "Down",       hint: "Look downward (toward the bottom edge)." },
  SW:    { code: "SW",    arrow: "↙", label: "Southwest",  short: "Down-Left",  hint: "Look down and to her left." },
  W:     { code: "W",     arrow: "←", label: "West",       short: "Left",       hint: "Look to her left (screen left when mirrored)." },
  NW:    { code: "NW",    arrow: "↖", label: "Northwest",  short: "Up-Left",    hint: "Look up and to her left." },
  BLINK: { code: "BLINK", arrow: "◡", label: "Closed Eyes", short: "Blink",     hint: "Gently close both eyes during capture." },
};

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

const STORAGE_KEY = "nayan_phase1_calibration_v1";
const BLEND_SCALE = 0.14; // Keeps ARKit blendshapes roughly aligned with iris-ratio magnitude

function dist2D(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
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

  // Unit vector along eye corner baseline (points toward subject's left / West in unmirrored image)
  const ux = ax / eyeWidth;
  const uy = ay / eyeWidth;
  // Perpendicular unit vector pointing downward (South) in image coordinates
  const nx = -uy;
  const ny = ux;

  const mx = (pLeftImg.x + pRightImg.x) * 0.5;
  const my = (pLeftImg.y + pRightImg.y) * 0.5;
  const ox = pIris.x - mx;
  const oy = pIris.y - my;

  // Negate horizontal so user-perspective x<0 is West (her left) and x>0 is East (her right)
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

  // Also include a tight bounding box in normalized landmark coords for the magnified eye loupe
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
    // East (+): subject's right eye looks OUT, left eye looks IN
    const bxR = bs.eyeLookOutRight - bs.eyeLookInRight;
    const bxL = bs.eyeLookInLeft - bs.eyeLookOutLeft;
    blendX = (bxR + bxL) * 0.5;

    // South (+): looking DOWN minus UP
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
 * Manages neutral baseline, personal 9-point calibration, blink threshold,
 * and direction classification. Stores only compact numeric summaries locally.
 */
export class GazeClassifier {
  constructor() {
    this.neutral = null;      // { dx, dy, blendX, blendY, ear }
    this.classes = {};        // { C: stats, N: stats, ... }
    this.blinkEar = null;     // { closedEar, openEar, threshold }
    this.deadzone = 0.035;
    this.manualBlinkLimit = 0.17;
    this.load();
  }

  hasFullCalibration() {
    return ["C", ...DIRECTIONS_8].every((k) => Boolean(this.classes[k]));
  }

  calibratedCount() {
    return ["C", ...DIRECTIONS_8].filter((k) => Boolean(this.classes[k])).length;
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
      // Sit 45% of the way from closed to open so partial downward gaze stays distinct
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

  reset() {
    this.neutral = null;
    this.classes = {};
    this.blinkEar = null;
    try {
      localStorage.removeItem(STORAGE_KEY);
    } catch {
      // Ignore storage errors (private mode, etc.)
    }
  }

  getBlinkThreshold() {
    return this.manualBlinkLimit;
  }

  /**
   * Computes compass-plot relative vector (roughly scaled to [-1, 1] for display).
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
   * Estimates discrete direction (C or one of N, NE, E, SE, S, SW, W, NW).
   */
  classify(f, useCalibrated = true) {
    const { relDx, relDy } = this.getRelativeVector(f);
    const calibratedKeys = Object.keys(this.classes);

    // Personalized variance-weighted prototype matching once at least Center + 2 directions exist
    if (useCalibrated && this.classes.C && calibratedKeys.length >= 4) {
      const v = vectorize(f);
      // Regularization floors prevent overly narrow variance on tiny samples from exploding
      const floor = [0.0005, 0.0004, 0.0009, 0.0009];
      // Slight extra weight on geometric iris position vs blendshapes
      const axisWeight = [1.35, 1.35, 0.75, 0.85];

      const scored = [];
      for (const code of calibratedKeys) {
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

      // Softmax-like confidence using relative distance gap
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

    // Raw uncalibrated fallback (relative to neutral baseline if set)
    // Combine iris displacement with subtle vertical blendshape assist for downward gaze
    const adjDx = relDx + (f.blendX - (this.neutral?.blendX || 0)) * BLEND_SCALE * 0.4;
    const adjDy = relDy + (f.blendY - (this.neutral?.blendY || 0)) * BLEND_SCALE * 0.55;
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

    // Screen angle: 0° = East, +90° = South, -90° = North, ±180° = West
    const angleDeg = (Math.atan2(adjDy, adjDx) * 180) / Math.PI;
    let direction = "E";
    if (angleDeg >= -22.5 && angleDeg < 22.5) direction = "E";
    else if (angleDeg >= 22.5 && angleDeg < 67.5) direction = "SE";
    else if (angleDeg >= 67.5 && angleDeg < 112.5) direction = "S";
    else if (angleDeg >= 112.5 && angleDeg < 157.5) direction = "SW";
    else if (angleDeg >= -67.5 && angleDeg < -22.5) direction = "NE";
    else if (angleDeg >= -112.5 && angleDeg < -67.5) direction = "N";
    else if (angleDeg >= -157.5 && angleDeg < -112.5) direction = "NW";
    else direction = "W";

    // Distance from nearest sector boundary gives a rough directional confidence
    const sectorCenter = { E: 0, SE: 45, S: 90, SW: 135, W: 180, NW: -135, N: -90, NE: -45 }[direction];
    let diff = Math.abs(angleDeg - sectorCenter);
    if (diff > 180) diff = 360 - diff;
    const angleFactor = 1 - diff / 22.5;
    const magFactor = Math.min(1, (mag - this.deadzone) / (this.deadzone * 1.4));
    const confidence = Math.max(0.15, Math.min(0.98, 0.45 + 0.35 * magFactor + 0.2 * angleFactor));

    return {
      direction,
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
      const raw = localStorage.getItem(STORAGE_KEY);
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
export function buildCsvExport(trials) {
  const header = [
    "trial",
    "timestamp_iso",
    "target",
    "prev_target",
    "predicted",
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
    t.timestampIso,
    t.target,
    t.prevTarget || "",
    t.predicted,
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
