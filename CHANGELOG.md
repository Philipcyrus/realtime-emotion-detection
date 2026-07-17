# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- World-class README with architecture diagrams, usage tables, and FAQ.
- `docs/ARCHITECTURE.md`, `docs/ROADMAP.md`, and `docs/FAQ.md`.
- Community health files: `LICENSE` (MIT), `CONTRIBUTING.md`, `SECURITY.md`,
  `CODE_OF_CONDUCT.md`, `SUPPORT.md`.
- GitHub templates under `.github/` (issue templates, PR template, funding,
  Dependabot) and a CI workflow running the unit tests on push and pull request.
- Release metadata in `pyproject.toml` (license, authors, keywords, URLs,
  classifiers) and an optional `dev` dependency group.
- Unit test for face preprocessing (`tests/test_preprocessing.py`).

### Changed

- Preprocessing now passes raw `0–255` grayscale values; pixel rescaling is
  handled by the model's in-graph `Rescaling` layer, keeping the training and
  inference paths consistent.
- Hardened `.gitignore` (Python build artifacts, OS files, broader secret
  coverage).

### Removed

- Portfolio-specific documentation and machine-specific paths from the README.

## [0.1.0] - 2024-06-14

### Added

- Real-time webcam emotion detection with OpenCV.
- Keras/TensorFlow model loading, training, and evaluation commands.
- Still-image prediction and privacy-safe JSON/HTML reporting.
- Demo-data generation and FER2013-style dataset import tooling.
- Project scripts for setup checks, live runs, training, evaluation, and smoke tests.
- Unit tests covering configuration, datasets, model behavior, reporting, and core data models.
- Repository hygiene for GitHub publishing (ignored local data, reports, model binaries, virtual environments, and local tool metadata).

[Unreleased]: https://github.com/Philipcyrus/realtime-emotion-detection/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/Philipcyrus/realtime-emotion-detection/releases/tag/v0.1.0
