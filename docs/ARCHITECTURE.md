# Architecture

This document describes how Real-Time Emotion Detection is organized, how data
flows through it, the key design decisions, and where to extend it.

## Goals

- A small, readable, **end-to-end** computer-vision pipeline.
- Clear separation between the **real-time runtime** and the **offline
  data/model pipeline**.
- **Privacy by design** — no webcam frames are persisted.
- Fast startup and testability by deferring heavy imports (`cv2`, `tensorflow`).

## High-level layout

The application is a Python package under `src/emotion_detection/`, driven by a
single argparse CLI (`app.py`). Modules are small and single-purpose:

| Module | Responsibility |
|---|---|
| `app.py` | CLI entrypoint; parses subcommands and dispatches to the right module. |
| `config.py` | Immutable `RuntimeConfig` dataclass, default label set, validation. |
| `camera.py` | The webcam loop — capture, coordinate detect→classify, draw overlays, drive reporting. |
| `face_detection.py` | `HaarFaceDetector` — OpenCV Haar-cascade frontal face detection. |
| `preprocessing.py` | `preprocess_face` — BGR crop → `48×48×1` grayscale batch. |
| `emotion_model.py` | `KerasEmotionClassifier`, `DemoEmotionClassifier`, and a factory that picks one. |
| `models.py` | Shared frozen dataclasses: `FaceBox`, `EmotionPrediction`, `DetectionResult`. |
| `session.py` | `SessionTracker` / `SessionSummary` — privacy-safe metric aggregation. |
| `reporting.py` | JSON + HTML session report export. |
| `training.py` | CNN architecture (`build_emotion_model`) and the training loop. |
| `evaluation.py` | Evaluate a saved model against an image-folder dataset. |
| `inference.py` | Still-image prediction (`predict_image`). |
| `dataset.py` | FER2013 Hugging Face import, synthetic demo data, image-folder loading. |
| `doctor.py` | Environment health report (Python, libs, model, cameras). |

## Real-time data flow

The webcam runtime (`EmotionCameraApp.run`) is a thin coordinator:

```mermaid
flowchart TD
    A[VideoCapture.read] --> B{frame ok?}
    B -- no --> ERR[raise RuntimeError]
    B -- yes --> C[HaarFaceDetector.detect]
    C --> D[for each FaceBox: crop frame]
    D --> E[preprocess_face → 48x48x1]
    E --> F[EmotionClassifier.predict]
    F --> G[SessionTracker.record_detection]
    C --> H[SessionTracker.record_frame with FPS]
    F --> I[draw box + label + FPS overlay]
    I --> J{headless?}
    J -- no --> K[cv2.imshow + waitKey q/Esc]
    J -- yes/after max_frames --> L[break]
    L --> M[SessionTracker.summarize]
    M --> N{report_dir set?}
    N -- yes --> O[export_session_report → JSON + HTML]
```

Key points:

- **One frame at a time.** Each detected face is cropped, preprocessed, and
  classified independently.
- **FPS** is measured with `time.perf_counter()` between frames and both drawn
  and recorded.
- **Camera fallback:** `_open_capture` tries the requested index first, then
  indexes `0–3`, before raising.
- **Termination:** either a keypress (`q`/`Esc`) in windowed mode, or reaching
  `--max-frames` (required for `--headless`).

## Offline data & model pipeline

```mermaid
flowchart LR
    HF[Hugging Face<br/>AutumnQiu/fer2013] -->|download-fer2013| IMG[image folders<br/>train/ validation/]
    SYN[make-demo-data] --> IMG
    IMG -->|load_image_folder_arrays| ARR[grayscale arrays<br/>+ one-hot labels]
    ARR -->|train| FIT[build_emotion_model → fit]
    FIT --> SAVE[(model.keras + metadata.json)]
    SAVE -->|evaluate| METRICS[metrics JSON]
    SAVE -->|run / predict-image| PRED[live / still predictions]
```

### Model architecture (`build_emotion_model`)

An augmented CNN (`augmented_cnn_v2`) for `48×48×1` grayscale input:

- In-graph augmentation: `RandomFlip`, `RandomRotation`, `RandomZoom`,
  `RandomTranslation`, `RandomContrast`.
- `Rescaling(1/255)` **inside the model**, so preprocessing passes raw
  `0–255` values and the training/inference scaling always matches.
- Four conv blocks (32 → 64 → 128 → 256 filters), each: two `Conv2D` +
  `BatchNormalization` + ReLU, then `MaxPooling2D` + `Dropout`, with L2 kernel
  regularization.
- `GlobalAveragePooling2D` → `Dense(256)` + BN + Dropout → `Dense(num_classes,
  softmax)`.

Training uses Adam, categorical cross-entropy with label smoothing, class
weights (to offset FER2013's imbalance — e.g. the small `disgust` class),
`ReduceLROnPlateau`, and `EarlyStopping` with best-weight restore.

### Model metadata

Every trained model is saved next to a `*.metadata.json` sibling containing
labels, input shape, epochs, sample/class counts, class weights, and final +
best metrics. This metadata is what powers:

- **Automatic label ordering** at inference time (`labels_from_metadata`).
- **On-screen quality warnings** (`_metadata_warning`) for starter or
  low-accuracy models.

## Privacy model

`SessionTracker` aggregates only derived numbers — frame counts, FPS, per-label
counts, confidences, and a timeline of `{offset, label, confidence, source,
face-box}` entries. **No pixel data is retained or written.** `reporting.py`
renders these into JSON and a self-contained HTML file.

## Classifier selection

`create_classifier(model_path, labels)`:

1. If `model_path is None` → `DemoEmotionClassifier` (labelled heuristic).
2. Else try to load a `KerasEmotionClassifier` (resolving labels from metadata);
   on **any** load failure, log the reason and fall back to the demo
   classifier so the app still runs.

Both classifiers satisfy the `EmotionClassifier` `Protocol` (`source`,
`warning`, `predict`), so the camera loop is agnostic to which is active.

## Design decisions

- **Deferred imports.** `cv2` and `tensorflow` are imported inside functions,
  not at module top-level, so `--help`, `doctor`, and unit tests run without
  paying the TensorFlow import cost.
- **Immutable config.** `RuntimeConfig` is a frozen dataclass built via
  `from_values`, centralizing validation (e.g. headless requires max-frames).
- **Protocol-based classifiers.** New backends can be added without touching
  the runtime.
- **Image-folder convention.** Datasets are plain `split/label/*.png` trees,
  making external data trivial to drop in.

## Extension points

- **New face detector:** implement a class with `detect(frame_bgr) ->
  list[FaceBox]` and inject it in `app._run_webcam`.
- **New classifier backend:** implement the `EmotionClassifier` protocol and
  extend `create_classifier`.
- **New dataset source:** add an importer to `dataset.py` that writes the
  standard image-folder layout.
- **New report format:** add a renderer alongside `render_html_report` in
  `reporting.py`.
