# Project NAYAN — Phase 1 Prototype (4-Direction Model)

Local-only browser prototype for testing front-camera eye & iris detection on a **Samsung Galaxy Tab S9 FE+**.

By default, the system focuses on **4 reliable cardinal directions** — **UP, RIGHT, DOWN, and LEFT** — because downward diagonals (`SE`, `SW`) can overlap when upper eyelids partially cover the iris.

The architecture is **modular**: additional directions (such as diagonals or a custom 6-direction colour-board layout) are defined via `DIRECTION_PRESETS` in `eyeTracker.js` and can be toggled from the tuning drawer without rewriting classification logic.

## Live HTTPS Site
- https://nupoor1410.github.io/project-nayan/

## Privacy & Processing Guarantee
- All video frames stay strictly in browser memory.
- No video or images are recorded, saved, or uploaded.
- Calibration statistics (tiny numeric averages keyed by direction code) are stored locally in browser `localStorage` on the tablet and can be cleared anytime.
- Switching between `cardinal4` and `compass8` preserves previously saved per-direction samples.

## Files
- `index.html` — Landscape tablet UI with camera stage, dual eye loupes, 4-direction cross (expands to 8-direction if enabled), and Live / Calibrate / Test modes
- `styles.css` — Calm, high-contrast caregiver-friendly theme
- `eyeTracker.js` — Roll-invariant binocular iris features, `DIRECTION_META` / `DIRECTION_PRESETS` modular config, EAR blink gating, variance-weighted calibrated classifier, numeric CSV export
- `app.js` — Dynamic camera capability probing (`getSettings()` / `getCapabilities()`), optional zoom slider, MediaPipe `FaceLandmarker` loop (`GPU → CPU` fallback), calibration & test-round workflow

## Adding Custom Directions Later
In `eyeTracker.js`, add an entry to `DIRECTION_PRESETS` (or pass any subset of `DIRECTION_META` codes to `GazeClassifier.setActiveDirections()`):

```js
custom6: {
  id: "custom6",
  name: "6-Direction (Colour Board)",
  directions: ["N", "NE", "E", "SE", "SW", "W"],
  testRepeatsPerDir: 2,
}
```

## Quick Test Flow (4-Direction Default)
1. Open `https://nupoor1410.github.io/project-nayan/` in Chrome on your **Samsung Galaxy Tab S9 FE+** (landscape).
2. Tap **Start Camera** and verify both yellow iris circles track cleanly in the **magnified eye loupes**.
3. Tap **Set Center** in **Live** and check **UP, RIGHT, DOWN, LEFT**.
4. Switch to **Calibrate** (6 short steps: `CENTER`, `UP`, `RIGHT`, `DOWN`, `LEFT`, `BLINK`).
5. Run the **12-Prompt Test Round** (3 per direction, direct transitions enabled) and export the numeric CSV to review accuracy.
