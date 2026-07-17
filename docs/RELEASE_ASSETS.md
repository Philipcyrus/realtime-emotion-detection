# Release Assets (v0.1.0)

Copy-paste-ready metadata for the first public GitHub release. This file is a
maintainer reference — not user documentation.

## Repository "About" description (≤ 350 chars)

> Real-time, privacy-first webcam emotion detection in Python. Face detection with OpenCV, a trainable Keras CNN, FER2013 import, still-image prediction, and privacy-safe JSON/HTML session reports — all from one CLI. No frames are ever stored.

Short version (for the About sidebar):

> 🎭 Real-time, privacy-first webcam emotion detection (OpenCV + TensorFlow/Keras) with a full train → evaluate → run CLI.

## GitHub Topics

```
emotion-detection
facial-expression-recognition
computer-vision
opencv
tensorflow
keras
deep-learning
webcam
fer2013
real-time
python
machine-learning
privacy
cnn
cli
```

## Website field

```
https://github.com/Philipcyrus/realtime-emotion-detection#readme
```

## Social preview text (for the 1280×640 card)

**Title:** Real-Time Emotion Detection
**Subtitle:** Privacy-first webcam emotion recognition · Python · OpenCV · TensorFlow/Keras

## Suggested badges (already in README)

- CI status — `actions/workflows/ci.yml/badge.svg`
- Python 3.11+ — shields.io
- License: MIT — shields.io
- Tests: unittest — shields.io
- Platform: Windows | macOS | Linux — shields.io

## Version tag

```
v0.1.0
```

Create and push after merging the release-prep changes:

```bash
git tag -a v0.1.0 -m "First public release"
git push origin v0.1.0
```

## Release notes (v0.1.0)

Title: **v0.1.0 — First public release**

```markdown
🎭 **Real-Time Emotion Detection v0.1.0** — the first public release.

A clean, modular, privacy-first computer-vision pipeline that detects facial
emotions live from your webcam — and never stores a single frame.

### Highlights
- 🎥 **Real-time webcam inference** with face boxes, emotion labels, confidence, and live FPS.
- 🧠 **Trainable Keras CNN** (`augmented_cnn_v2`) — augmentation, batch norm, dropout, L2, class weighting.
- 📊 **Evaluate & predict** — score a saved model against a dataset, or classify a single image.
- 📁 **Dataset tooling** — import FER2013 from Hugging Face or generate synthetic smoke data.
- 📝 **Privacy-safe reports** — JSON + styled HTML session summaries, metrics only.
- 🩺 **`doctor` & `probe-camera`** utilities for painless setup.
- 🪶 **Graceful fallback** to a labelled heuristic classifier when no model is present.

### Get started
```bash
git clone https://github.com/Philipcyrus/realtime-emotion-detection.git
cd realtime-emotion-detection
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt && python -m pip install -e .
emotion-detect doctor
emotion-detect run --camera-index 0
```

See the [README](https://github.com/Philipcyrus/realtime-emotion-detection#readme)
and [docs/](https://github.com/Philipcyrus/realtime-emotion-detection/tree/main/docs)
for the full guide.

**Note:** the bundled model reaches ~56% validation accuracy on 7-class FER2013 —
a solid baseline on a noisy dataset, but not a production-grade recognizer.

Full changelog: [CHANGELOG.md](https://github.com/Philipcyrus/realtime-emotion-detection/blob/main/CHANGELOG.md)
```

## Release announcement (social / short-form)

> 🎭 Just released Real-Time Emotion Detection v0.1.0 — a privacy-first webcam
> emotion classifier in Python. Live OpenCV face detection, a trainable Keras
> CNN, FER2013 import, and JSON/HTML session reports. It never stores a single
> frame. MIT-licensed. ⭐
> https://github.com/Philipcyrus/realtime-emotion-detection
