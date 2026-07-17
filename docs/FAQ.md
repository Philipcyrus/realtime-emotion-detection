# Frequently Asked Questions

## Usage

### The app shows my face but the emotion label is wrong. Is something broken?

No. If the app draws a box around your face, the camera and face-detection paths
are working correctly. Wrong labels are a **model-quality** issue, not a bug. You
are most likely running the demo classifier or a low-accuracy model. Train on
real FER2013 data (see the README Quick Start) for better results.

### Why is there no model file after I clone the repo?

Trained model binaries (`assets/models/*.keras`) are intentionally git-ignored —
they are large and fully reproducible from the training commands. On a fresh
clone the app falls back to the labelled **demo classifier** until you train or
supply a model.

### What is the "demo classifier"?

`DemoEmotionClassifier` is a deterministic heuristic based on crop brightness and
contrast. It exists only so the application is usable before a trained model is
added. It is **not** a scientific emotion model and is always labelled as
heuristic on-screen and in reports (`source: "demo"`).

### How do I pick the right camera index?

Run `emotion-detect probe-camera --max-index 3` and use whichever index reports
`"opened": true`. If your configured index is unavailable, `run` also
auto-tries indexes `0–3` before giving up.

### How do I stop a live run?

Press `q` or `Esc` in the window. In `--headless` mode, the run stops
automatically after `--max-frames` frames (which headless mode requires).

## Privacy

### Does this store or upload my webcam video?

No. Frames are processed in memory and never written to disk or transmitted.
Session reports contain only aggregate metrics (counts, FPS, confidence, and an
emotion timeline) — never image data.

### What exactly is in a session report?

Session name, start/end timestamps, duration, frames processed, faces detected,
average FPS, average confidence, an emotion-count distribution, and a per-event
timeline with time offset, label, confidence, source, and the face bounding-box
coordinates. Both a `.json` and a styled `.html` file are written.

## Models & data

### What accuracy should I expect?

The `augmented_cnn_v2` architecture reaches roughly **55–56% validation
accuracy** on 7-class FER2013. FER2013 is a noisy benchmark (human accuracy is
around 65%), so this is a reasonable baseline — but not a production-grade
recognizer.

### Which emotions are supported?

The seven default classes: `angry`, `disgust`, `fear`, `happy`, `sad`,
`surprise`, `neutral`. You can override the set with `--labels`, and trained
models carry their own label order via metadata.

### Where does the training data come from?

`download-fer2013` streams the Hugging Face dataset
[`AutumnQiu/fer2013`](https://huggingface.co/datasets/AutumnQiu/fer2013) into the
image-folder layout the trainer expects. You can also point the trainer at any
`split/label/*.png` folder tree.

### Can I use my own dataset?

Yes. Arrange images as `train/<label>/*.png` and `validation/<label>/*.png`,
then pass those directories to `train`. Supported extensions: `.jpg`, `.jpeg`,
`.png`, `.bmp`, `.webp`.

## Troubleshooting

### `Could not open a webcam at indexes 0-3`

No camera was available. Check OS camera permissions, close other apps using the
camera, and confirm a working index with `probe-camera`.

### TensorFlow is slow to import or install

TensorFlow is a large dependency. `--help`, `doctor`, and most tests avoid
importing it (imports are deferred), but `train`/`evaluate`/`run` with a Keras
model do load it. A GPU-enabled build speeds up training but is optional.

### Nothing happens / no window in headless mode

That is expected — `--headless` runs without a window and only writes reports.
Remove `--headless` to see the live window.
