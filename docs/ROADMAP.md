# Roadmap

This roadmap reflects intended direction. It is not a commitment or a schedule,
and priorities may change. Ideas and pull requests are welcome — see
[CONTRIBUTING.md](../CONTRIBUTING.md).

## ✅ Current (shipped)

- Real-time webcam emotion detection with OpenCV Haar face detection.
- Augmented Keras CNN (`augmented_cnn_v2`) training pipeline.
- Saved-model evaluation and still-image prediction.
- FER2013 import from Hugging Face + synthetic demo-data generation.
- Privacy-safe JSON + HTML session reports.
- Environment `doctor` and camera `probe-camera` utilities.
- Graceful demo-classifier fallback with on-screen quality warnings.
- Unit test suite and Windows/Bash helper scripts.

## 🔜 Near-term

- Publish a CI pipeline running the unit tests on push/PR. *(in progress)*
- Add optional linting/formatting (e.g. `ruff`) as dev extras.
- Document a pre-trained model download option so first-run needs no training.
- Add screenshots and a demo GIF to the README.
- Expand test coverage for the training and evaluation modules.

## 🌅 Future (exploratory)

- DNN-based face detection (OpenCV DNN / MediaPipe) as an alternative to Haar.
- Additional dataset importers (e.g. AffectNet-style, custom folders).
- Confidence smoothing / temporal aggregation across frames.
- Optional per-face emotion probability breakdown in reports.
- Packaging for PyPI distribution.
- Model export to ONNX / TFLite for lighter deployment.

## 🚫 Out of scope

- Emotion inference as a clinical, diagnostic, or surveillance tool.
- Storing or transmitting webcam frames (conflicts with the privacy model).
- Identity recognition or biometric tracking of individuals.
- Guaranteed production-grade accuracy — this is an educational reference
  pipeline, and FER2013 is a noisy benchmark dataset.
