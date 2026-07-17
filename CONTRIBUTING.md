# Contributing

Thanks for your interest in improving Real-Time Emotion Detection! This project
aims to stay small, readable, and honest about what it does. Contributions of
all sizes are welcome — bug fixes, docs, tests, and focused features.

By participating, you agree to abide by our [Code of Conduct](CODE_OF_CONDUCT.md).

## Development setup

Requires Python **3.11+**.

```bash
# Fork and clone your fork
git clone https://github.com/<your-username>/realtime-emotion-detection.git
cd realtime-emotion-detection

# Create and activate a virtual environment
python -m venv .venv
# macOS/Linux:        source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Windows Git Bash:   source .venv/Scripts/activate

# Install dependencies and the package in editable mode
python -m pip install -r requirements.txt
python -m pip install -e .
```

Verify your setup:

```bash
python -m pip check
python -m emotion_detection.app --help
emotion-detect doctor
```

## Running the tests

The suite uses the standard-library `unittest` runner and does **not** require a
camera or a trained model:

```bash
python -m unittest discover -s tests
```

Please add or update tests for any behavior you change. Tests live in `tests/`
and follow the `test_*.py` / `TestCase` convention. Keep them fast — avoid
importing `tensorflow` in tests unless a test specifically needs it (the source
code defers those imports, and tests should too).

## Coding conventions

- **Python 3.11+**, with `from __future__ import annotations` and modern type
  hints.
- **Small, single-responsibility modules** — match the existing structure.
- **Docstrings** on public functions and classes.
- **Defer heavy imports** (`cv2`, `tensorflow`) to inside functions so startup
  and tests stay fast.
- Prefer **immutable dataclasses** for data structures (see `models.py`,
  `config.py`).
- Keep the **privacy model intact**: never persist or transmit webcam frames.
- Match the surrounding code's style, naming, and comment density.

## Scope

This is an educational, reference-quality pipeline. Please keep pull requests
focused. Before large or architectural changes, open an issue to discuss the
approach. Out-of-scope directions are listed in [docs/ROADMAP.md](docs/ROADMAP.md).

## Pull request workflow

1. Create a topic branch from `main` (e.g. `fix/camera-fallback`).
2. Make your change with accompanying tests and docs.
3. Run `python -m unittest discover -s tests` and confirm it passes.
4. Keep commits focused; write clear commit messages.
5. Open a pull request against `main` using the PR template. Describe **what**
   changed and **why**, and link any related issue.
6. CI runs the test suite on your PR — please keep it green.

## Issue workflow

- **Bugs:** use the Bug Report template. Include your OS, Python version, the
  command you ran, and the full output of `emotion-detect doctor`.
- **Features:** use the Feature Request template and explain the use case.
- **Questions:** use the Question template or start a discussion.

## Reporting security issues

Please do **not** open a public issue for security vulnerabilities. Follow the
process in [SECURITY.md](SECURITY.md).
