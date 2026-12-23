# Project NAYAN — Phase 1 Prototype

Local-only browser prototype for testing front-camera eye & iris detection and 8-direction classification on a **Samsung Galaxy Tab S9 FE+**.

## Privacy & Processing Guarantee
- All video frames from the front camera stay strictly in browser memory.
- No video or images are recorded, saved, or uploaded.
- Calibration statistics (tiny numeric averages only) are stored locally in browser `localStorage` on the tablet and can be cleared anytime.
- The MediaPipe `FaceLandmarker` WASM/model files (~4 MB total) are fetched once from Google/jsDelivr CDNs on first launch and cached by Chrome; inference runs locally on the tablet (`GPU` with automatic `CPU` fallback).

## Files
- `index.html` — Layout for landscape tablet (camera stage, dual eye loupes, 8-direction compass, Live / Calibrate / Test modes)
- `styles.css` — Calm, high-contrast caregiver-friendly theme
- `eyeTracker.js` — Roll-invariant binocular iris feature extraction, iris pixel-width measurement, EAR blink gating, 9-point + blink personal classifier, numeric CSV export
- `app.js` — Dynamic camera capability probing (`getSettings()` / `getCapabilities()`), optional zoom slider (auto-shown if supported), MediaPipe loop, calibration & test-round workflow

## Running on the Samsung Galaxy Tab S9 FE+

Android Chrome requires a **secure context** (`HTTPS` or `localhost`) for `getUserMedia()` front-camera access—opening `index.html` directly via `file://` will not work.

### Option A: USB Cable (`adb reverse` — recommended for local testing)
1. On your computer, serve this folder locally:
   ```bash
   cd project-nayan
   python3 -m http.server 8000
   ```
2. Connect the Galaxy Tab S9 FE+ via USB (with USB Debugging enabled) and forward port `8000`:
   ```bash
   adb reverse tcp:8000 tcp:8000
   ```
3. On the tablet, open **Chrome** and visit:
   ```
   http://localhost:8000
   ```

### Option B: Static HTTPS Host (no USB cable needed)
Deploy this folder (`index.html`, `styles.css`, `app.js`, `eyeTracker.js`) to any static HTTPS host (e.g., GitHub Pages, Netlify, Cloudflare Pages). Even when served from HTTPS, **100% of camera processing stays local on the tablet**.

## Notes for Samsung Galaxy Tab S9 FE+
- Use **landscape orientation** so the centered long-edge front camera aligns naturally with her face.
- Because the Tab S9 FE+ has an **ultra-wide front camera**, eyes can appear smaller in pixels at longer distances:
  - Test at ~35–45 cm first and check the **Iris Width** metric (`≥22 px` ideal; `14–21 px` marginal; `<14 px` low).
  - Switch the resolution preset between **Auto / Max**, **1080p**, and **720p** to compare iris pixels vs. FPS.
  - If the browser exposes a camera zoom capability, a **Camera Zoom** slider appears automatically beneath the preview.
  - Expand **Inspect detected camera capabilities & tuning** to see the exact `getSettings()` and `getCapabilities()` reported by your tablet.
- Notice any difference when positioning the camera **slightly below eye level** vs. eye level—slightly below often reveals more iris during **South (S / SE / SW)** gaze.

## Quick Phase 1 Test Flow
1. Tap **Start Camera** and allow permission.
2. Verify both yellow iris circles lock accurately on her pupils in the **magnified eye loupes**.
3. Tap **Set Center** in the **Live** tab and test moving through all 8 directions.
4. Switch to **Calibrate** and capture `Center`, all 8 directions, and `Closed Eyes (Blink)`.
5. Switch to **Test Round** (16 randomized prompts with direct transitions enabled), then tap **Export Numeric CSV** (numbers only, zero video) to share results for Phase 2 analysis.
