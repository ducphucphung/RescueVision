# RescueVision

RescueVision is a computer vision project for drone-assisted wilderness search
and rescue. It detects people in RGB and thermal imagery and supports
single-modality inference or RGB-thermal late fusion through a Streamlit app.

The project was developed with the WiSARD dataset. The dataset and trained
model weights are not included in this repository because they are too large
for normal GitHub storage.

## Features

- RGB and thermal person detection with Ultralytics YOLO
- RGB-thermal late fusion using IoU matching and weighted box averaging
- Image, ZIP, and video input in a Streamlit interface
- Dataset validation and manifest generation
- Image preprocessing and YOLO dataset preparation
- SQLite storage utilities for inference metadata
- Unit tests for the core data, preprocessing, storage, and training modules

## Repository structure

```text
.
|-- app.py                 # Streamlit application
|-- sar_vision/            # Reusable application and data pipeline code
|   |-- data/              # Dataset models, manifests, and validation
|   |-- inference/         # Single-model and late-fusion inference
|   |-- preprocessing/     # Image transforms and RGB cropping
|   |-- storage/           # SQLite persistence
|   |-- training/          # YOLO dataset preparation
|   `-- ui/                # Visualization helpers
|-- experiment/            # Training notebooks and research scripts
|-- tests/                 # Pytest test suite
|-- datasets/              # Local dataset location (contents ignored by Git)
|-- PROJECT_GUIDE.md       # Extended project and implementation notes
`-- requirements.txt
```

The existing layout separates the reusable package from exploratory notebooks,
so no additional source reorganization is required.

## Installation

Create and activate a virtual environment, then install the dependencies:

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On macOS or Linux:

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Local assets

### Dataset

Place the WiSARD data under:

```text
datasets/WiSARDv1/
```

See [datasets/README.md](datasets/README.md) for details. Dataset contents are
ignored by Git; only the instructions file is committed.

### Model weights

Place trained checkpoints under `artifacts/models/`. The Streamlit app uses
these default paths:

```text
artifacts/models/rgb_best_26s.pt
artifacts/models/Thermal_yolo26m.pt
```

You can select different checkpoint paths on the app's **Model Setup** page.
Model weights and other generated artifacts are ignored by Git.

## Run the application

```bash
python -m streamlit run app.py
```

Open the local URL shown by Streamlit. The inference page supports:

- **RGB only:** an RGB image or video
- **Thermal only:** a thermal image or video
- **Multimodal (late fusion):** paired RGB-cropped and thermal images, ZIPs,
  multiple files, or two videos

For multimodal images, frames are paired using the numeric ID after the last
underscore in each filename. For example, `scene_rgb_000001.jpg` and
`scene_thermal_001.jpg` are treated as frame 1.

## Dataset validation

```bash
python -m sar_vision.data.validator
```

This creates local manifest and summary files under `artifacts/cache/`.

## Tests

```bash
python -m pytest tests -q
```

## Experiment code

The `experiment/` directory records training, preprocessing, fusion, and
evaluation work. Its local training data belongs under `experiment/datasets/`,
while checkpoints belong under `artifacts/models/`; both locations are ignored
by Git. The production-facing workflow is the top-level `app.py` and the
`sar_vision` package.

For a longer description of the project, see
[PROJECT_GUIDE.md](PROJECT_GUIDE.md).

## GitHub upload

After creating an empty repository on GitHub, run:

```bash
git add .
git commit -m "Initial RescueVision project"
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
git push -u origin main
```

Do not force-add datasets, model checkpoints, generated outputs, secrets, or
virtual-environment files. They are intentionally excluded by `.gitignore`.
