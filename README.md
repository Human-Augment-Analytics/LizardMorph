# ML-Morph Web

**Live Tryout:** [https://haag-1.cc.gatech.edu/](https://haag-1.cc.gatech.edu/)

This app is built on the machine learning toolbox ml-morph. This app has a pre-trained model to predict 34 landmarks on lizard anole x-rays, as well as models for toe pads.

To learn more about the ml-morph toolbox: 
Porto, A. and Voje, K.L., 2020. ML‐morph: A fast, accurate and general approach for automated detection and landmarking of biological structures in images. Methods in Ecology and Evolution, 11(4), pp.500-512.

## Review a batch of toepad scans

[Reproduce the Spring 2026 tag demo](docs/card-ocr.md) with a blank form and
public model files. The guide covers setup, a correction, and the two files
to check after export. No lab scans or cluster account are needed to try it.

1. Choose **Toepad View** and **Upload Toepad Scans**. Give each scan a distinct filename stem. For example, `A.png` and `A.jpg` would share the same stored name.
2. Turn **Toepad Grid** on. Click a digit to center it on the full image, or use its enlarge button to inspect it in a dialog. **Edit Points** lets you drag a landmark in either view. Hold Shift or Alt to pan or zoom while editing. Use Ctrl+Z or ⌘Z to undo.
3. Check **Needs Review** for missing digits or detection confidence below 0.50. Confirm the ruler and the points on each digit. **Approve & Next** verifies the current specimen and advances through loaded images. Space or Enter does the same outside edit mode when no control has focus. Moving a verified landmark returns the specimen to **Needs Review**.
4. If the [optional card reader](docs/card-ocr.md) is configured, use **Read ID card** to check the new collection form against its OCR draft. The printed specimen number and the form's recapture ID are separate. Approving landmarks does not validate the card.
5. Choose **Export All Data** before leaving. Edits, approvals and card readings are kept in the open editor. Restoring uploaded images does not restore this review state.

The ZIP includes `review.csv` for every loaded specimen and `measurements.csv` with review status. TPS keeps predictor order. Use `landmarks.csv` to match each TPS row to its on-screen number. The standard model reserves 1–2 for the 10 mm ruler, 3–11 for the upper finger, 12–20 for the upper toe, 21–29 for the lower finger and 30–38 for the lower toe. Missing digits leave gaps. Check **More… → Measurements** before interpreting distances. With the default settings, missing ruler points yield `N/A`.

## Researcher handoff

Start with the [research handoff guide](docs/RESEARCH_HANDOFF.md) for validation
limits, provenance, and the publication checklist. The [training tutorial](tutorial.md)
describes the current seven-step wizard. Passing software tests does not establish
accuracy on a new species, imaging protocol, or specimen population.

## MLflow model versions

Use the [MLflow team guide](https://github.com/Human-Augment-Analytics/Lizard_Toepads/blob/main/docs/MLFLOW_TEAM_GUIDE.md)
for the complete training → PACE handoff → registration → app workflow and the
[local Docker runbook](deploy/mlflow-pilot/README.md) to start the integrated stack.
The [HTML guide and document map](https://github.com/Human-Augment-Analytics/Lizard_Toepads/blob/main/docs/mlflow-guide.html)
can be downloaded and opened in a browser.

A new MLflow model version is a selectable model inside this app. After explicit
registration, refresh **Research models**, choose **Import this version**, then
**Use this version**. Existing analyses keep their selected model identity. This
does not create a separate app, change the default or deploy code automatically.
New model architectures need a compatible inference adapter before import.
The supplied stack is private and loopback-only; shared access and scientific
promotion are separate operating and research decisions.

## Structure

- **Frontend**: Located in `frontend/`, built with React.
- **Backend**: Located in `backend/`, powered by Flask.

## Prerequisites

- **macOS or Linux**
- **uv** (for Python environment and package management); setup selects Python 3.10 for the pinned backend dependencies
- **Node.js 22.15.0** (see `.nvmrc`) + npm (for the frontend)
- The `models/` directory populated (see below for download script)
- **Reference Repo:** [Lizard_Toepads](https://github.com/Human-Augment-Analytics/Lizard_Toepads)

## 1. Clone the Repo

```bash
git clone https://github.com/Human-Augment-Analytics/LizardMorph.git AutoMorph
cd AutoMorph
```

## 2. Setup utilizing Make + uv

We use a Makefile to automate building the frontend and backend. If you don't have `uv` installed, you can install it quickly using their [official script](https://docs.astral.sh/uv/getting-started/installation/):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

On Linux, `uv` installs to `~/.local/bin`. If `uv` isn't found after install, add it to your PATH:

```bash
export PATH="$HOME/.local/bin:$PATH"
```

Once installed, simply run this command from the root directory to create the virtual environment, install Python backend dependencies, install the Node frontend modules, and **download the required models**:

```bash
make setup
```

If you only need to download/update the models later, you can run:

```bash
make download-models
```

> **Note:** `make download-models` uses `rsync` over SSH to a remote host. If you don't have access/keys on your machine, this step will fail/hang. In that case, populate `models/` manually and run:
>
> ```bash
> make setup-backend setup-frontend
> ```

Verify everything imported correctly for the backend:
```bash
PYTHONPATH=backend backend/.venv/bin/python backend/scripts/check_env.py
```

## 3. Configure Environment Variables

Copy the example and fill in any missing paths:

```bash
cp .env.example .env
```

The `.env` file must live at the **repo root** (`AutoMorph/.env`), not inside `backend/`.

### Model configuration

| Variable | Example value | Description |
|----------|---------|-------------|
| `API_PORT` | `3005` | Port the Flask backend listens on |
| `TOEPAD_YOLO_MODEL` | `../models/lizard-toe-pad/yolo_obb_6class_h7.onnx` | YOLO OBB detector |
| `TOEPAD_TOE_PREDICTOR` | `../models/lizard-toe-pad/ml_morph_best.dat` | 9-point toe dlib predictor |
| `TOEPAD_FINGER_PREDICTOR` | `../models/lizard-toe-pad/ml_morph_best.dat` | 9-point finger dlib predictor ⚠️ |
| `TOEPAD_SCALE_PREDICTOR` | `../models/lizard-toe-pad/lizard_scale.dat` | 2-point ruler predictor |
| `ID_EXTRACTOR_MODEL` | `../models/lizard-toe-pad/yolo_bounding_box.pt` | Legacy YOLO for ID detection |
| `DORSAL_PREDICTOR_FILE` | `../models/lizard-x-ray/dorsal_predictor_clahe_best.dat` | Dorsal landmark predictor |
| `LATERAL_PREDICTOR_FILE` | `../models/lizard-x-ray/lateral_predictor_auto.dat` | Lateral landmark predictor |

> ⚠️ **`TOEPAD_FINGER_PREDICTOR` and `TOEPAD_SCALE_PREDICTOR` must NOT be swapped** — this causes fingers to get 2 ruler landmarks instead of 9.

### Optional variables

| Variable | Description |
|----------|-------------|
| `VITE_API_URL` | Frontend API base URL (default: `/api`) |
| `VITE_BASE_URL` | Frontend base path (default: empty) |
| `VITE_MODEL_API_URL` | Opt-in MLflow model API base URL; enables Research models (default: unset, hidden) |
| `MODEL_API_URL` | Backend URL of the MLflow model API used by registry import (default: `http://127.0.0.1:8000`) |
| `VITE_ALLOWED_HOSTS` | Comma-separated allowed ngrok/proxy hosts |
| `WEBHOOK_SECRET` | GitHub webhook secret for auto-deploy |
| `AUTOMORPH_HOSTED` | Set to `true` to enforce strict safety size/count limits on training uploads in shared public servers (default: `false`). `LIZARDMORPH_HOSTED` is supported for backward compatibility. |

### Full working `.env` example

```bash
API_PORT=3005
VITE_API_URL=/api

TOEPAD_YOLO_MODEL=../models/lizard-toe-pad/yolo_obb_6class_h7.onnx
TOEPAD_TOE_PREDICTOR=../models/lizard-toe-pad/ml_morph_best.dat
TOEPAD_FINGER_PREDICTOR=../models/lizard-toe-pad/ml_morph_best.dat
TOEPAD_SCALE_PREDICTOR=../models/lizard-toe-pad/lizard_scale.dat
ID_EXTRACTOR_MODEL=../models/lizard-toe-pad/yolo_bounding_box.pt

DORSAL_PREDICTOR_FILE=../models/lizard-x-ray/dorsal_predictor_clahe_best.dat
LATERAL_PREDICTOR_FILE=../models/lizard-x-ray/lateral_predictor_auto.dat
```

## 4. Required Model Files

All models go in `models/lizard-toe-pad/` and `models/lizard-x-ray/` (relative to repo root). These are **not in git**.

```
models/
├── lizard-toe-pad/
│   ├── yolo_obb_6class_h7.pt        ← Optional native PyTorch detector
│   ├── yolo_obb_6class_h7.onnx      ← Backend ONNX detector
│   ├── ml_morph_best.dat            ← Shared 9-point digit predictor
│   ├── lizard_scale.dat             ← 2-point ruler predictor
│   └── yolo_bounding_box.pt         ← ID text detection model
└── lizard-x-ray/
    ├── dorsal_predictor_clahe_best.dat ← Dorsal landmark predictor
    ├── scale_predictor_clahe.dat        ← X-ray scale predictor
    └── lateral_predictor_auto.dat       ← Lateral landmark predictor
```

Defaults use `ml_morph_best.dat` for both digit predictors and prefer
`yolo_obb_6class_h7_int8.onnx` when present, otherwise the float ONNX model.
Set explicit paths to record which model your experiment uses. The examples here
select the float ONNX detector. Desktop builds also require the INT8 model; see
[src-tauri/desktop-models.txt](src-tauri/desktop-models.txt) for the complete list.

(If the predictor is too big for your platform, ensure it is downloaded and placed as per the paths in your `.env` file.)

## 5. Start for Development

You can effortlessly start both the backend and frontend simultaneously with:

```bash
make dev
```

The API will be available at `http://localhost:3005` (or your configured `API_PORT`), and the UI will be at `http://localhost:5173`.

> **Note (ports / restarts):** `make dev` attempts to stop recognized Python app and Vite processes on the configured ports. It refuses to stop an unrecognized listener; stop that process yourself before restarting. Cancel with `Ctrl+C` to stop the dev processes.

### Setting up ngrok for External Access
If you want to make your local development server accessible from the internet:
https://ngrok.com/docs/getting-started/
1. Install ngrok:
   - Download from https://ngrok.com/download
   - Or `brew install ngrok` (macOS)

2. Configure ngrok:
   - Register a free account with ngrok 
   - Add your auth token
   ```bash
   ngrok config add-authtoken YOUR_AUTH_TOKEN
   ```

3. Update `.env` file with the following
   ```
   VITE_ALLOWED_HOSTS=your-subdomain.ngrok-free.app
   ```
   Replace `your-subdomain` with your actual ngrok subdomain (e.g., "8e41-123-45-67-89.ngrok-free.app")

4. Start ngrok tunnel (after starting your frontend server):
   ```bash
   ngrok http 5173  # Use your frontend port number
   ```

5. Copy the generated ngrok URL
   and update your `.env` file with this domain.

## 6. Desktop App Build (Tauri)

The desktop app bundles the Flask backend as a PyInstaller sidecar that the Rust
shell starts and supervises on `127.0.0.1:3005`.

```bash
npm install            # repo root, installs the Tauri CLI
npm run tauri:dev      # dev window against a `make dev` backend
npm run sidecar:build  # rebuild only the Python sidecar
npm run tauri:build    # frontend build + sidecar build + platform bundle
```

`npm run tauri:dev` does **not** package a backend: it drops a no-op stub in
`src-tauri/binaries/` and runs `make dev`, so the dev window talks to the backend
you started from source. The shell always probes port 3005, so leave `API_PORT`
at its default while developing. Only `tauri:build` produces a real sidecar.

Build prerequisites:

- A backend Python environment with the dependencies installed
  (`make setup-backend`). Point `AUTOMORPH_PYTHON` at a different interpreter to
  override it. PyInstaller is installed into that environment automatically when
  missing.
- Every model marked `required` in `src-tauri/desktop-models.txt` present on disk
  (`make download-models`). That file is the authoritative list of what the
  sidecar embeds; `optional` entries are bundled when present and skipped when
  not.
- The same OS **and** CPU architecture as the target — PyInstaller cannot
  cross-compile. An `x86_64` sidecar therefore needs an `x86_64` interpreter even
  on Apple Silicon: create `backend/.venv` under `arch -x86_64`, or point
  `AUTOMORPH_PYTHON` at such a Python.

The sidecar is reused unless the PyInstaller spec, `backend/requirements.txt`,
the model manifest, a bundled model, or a backend `.py`/`.json` file is newer
than the existing binary. Set `AUTOMORPH_FORCE_SIDECAR_BUILD=1` to rebuild
unconditionally.

## 7. Server Production Deployment

To set up and run the application on the current production server:

1. Clone the repository and install dependencies using `make setup`.
2. Configure the repo-root `.env` with model paths, API port, frontend base URL, and `WEBHOOK_SECRET`.
3. Build the frontend:
   ```bash
   cd frontend
   npm run build
   ```
4. Install the systemd service:
   ```bash
   sudo bash /var/www/AutoMorph/systemd/setup.sh
   ```

The backend service is defined in `systemd/lizardmorph-backend.service` and runs from `/var/www/AutoMorph/backend`. Backend logs go to `/var/log/automorph/` (or `/var/log/lizardmorph/`).

### GitHub CI/CD (auto-deploy on push to `main`)

This repo supports a simple webhook-driven deployment flow (pull latest `main`, rebuild frontend, restart backend).

- **One-time server setup** (installs systemd unit + sudoers rule):

```bash
sudo bash /var/www/AutoMorph/systemd/setup.sh
```

- **Deploy script** (what the webhook runs):
  - `./deploy.sh` (repo root)
  - Logs to `/var/log/automorph/deploy.log` (or `/var/log/lizardmorph/deploy.log`)

- **GitHub webhook**:
  - Add a webhook in the GitHub repo settings
  - **Payload URL**: `https://haag-1.cc.gatech.edu/webhook`
  - **Content type**: `application/json`
  - **Secret**: set `WEBHOOK_SECRET` in the repo-root `.env` on the server
  - **Events**: push

After setup, every push to `main` triggers a deploy. To inspect the last run:

```bash
tail -n 200 /var/log/automorph/deploy.log
```

## Vignette

1. Open a terminal and run `make dev`.
2. Navigate to http://localhost:5173 (or your specific port)
3. Hit upload on the webpage and select the picture from the folder `sample_image` in the project directory.
4. Use the export controls to download annotations. Keep the raw predictions and manually corrected exports separately; outputs are associated with the active session. After you edit landmarks, refreshing or leaving the page asks you to confirm until **Export All Data** succeeds; staying on the page keeps your edits.
5. Image should appear in the web browser. Landmarks on image can be moved to fix predictions.
6. Image can be viewed in three ways: original upload, color contrasted or inverted color.
7. Image can be downloaded for records.
8. For toes, after upload, each finger box should have **9 landmarks**, each toe box **9 landmarks**, and the ruler box **2 landmarks**.

## Validation

```bash
uv pip install --python backend/.venv/bin/python -r backend/requirements-dev.txt
make test
make lint
npm --prefix frontend run build
```

`pytest.ini` configures imports so backend tests run from the repository root.
The tests include synthetic data and stubbed inference; these are software
regression checks, not a held-out biological accuracy benchmark.

## Backend Utility Scripts

Navigate to the backend directory `cd backend`.
Run all scripts using `uv` efficiently within the virtual environment:
```bash
uv run python scripts/<script>.py --help
```

| Script | Purpose |
|--------|---------|
| `check_env.py` | Verify all required packages are importable in the current env |
| `run_yolo_inference.py` | Run YOLO OBB inference on a single image, print detections |
| `run_yolo_bulk.py` | Run YOLO OBB on a directory of images, report id/ruler detection |
| `run_yolo_legacy.py` | Run the legacy (non-OBB) bounding-box YOLO model on an image |
| `visualize_diff.py` | Visual diff of .pt vs .onnx landmark output side-by-side |
| `compare_models.py` | Numerical comparison of .pt vs .onnx landmark coordinates |
| `do_export.py` | Export a YOLO `.pt` model to ONNX (IR=8, opset=17) |
| `export_helper.py` | Set up an isolated venv for ONNX export to avoid env conflicts |
| `inspect_onnx.py` | Inspect ONNX model input/output shapes and run a dummy inference |
| `get_yolo_classes.py` | Print class name mapping from a YOLO `.pt` model |
| `predict_landmarks_flip.py` | Batch landmark prediction with vertical-flip inference |
| `toepad_preprocessing.py` | Preprocess toepad images before prediction |
| `test_api_extract_id.py` | Integration test for the `/extract_id` Flask endpoint |

## Troubleshooting

| Symptom / Issue | Likely Cause / Fix |
|-----------------|--------------------|
| **Missing predictor file error** | The machine learning model file (`dorsal_predictor_clahe_best.dat`) is required but not included in the repository due to its size. Download the predictor file and place it in the `models/lizard-x-ray/` directory. Update `.env`. |
| **Finger boxes have 2 landmarks** | `TOEPAD_FINGER_PREDICTOR` points to `lizard_scale.dat`. Fix `.env`, restart Flask. |
| **`No module named dlib`** | Wrong Python env. Verify the virtual environment with `uv` by running `make setup`. Make sure you use `uv run`. |
| **No boxes appear** | Inspect the API response and backend logs; verify model paths, detector class mapping, and confidence settings before changing the model. |
| **"No ID found" error** | Wrong model in `ID_EXTRACTOR_MODEL`. Check the path points to `yolo_bounding_box.pt`. |
| **Frontend not loading** | Check browser console for CORS errors; ensure the backend API URL is correctly set in `.env` or Vite config. |
| **Image processing errors** | Verify the uploaded image format is supported (JPG, PNG, TIF, BMP). |

### Desktop app (Tauri)

The desktop build runs its analysis backend on `127.0.0.1:3005` and accepts
requests only from ML-Morph Web’s own window.

| Symptom | Likely cause / fix |
|---------|--------------------|
| **"another program is already using port 3005"** | Quit that program — including an earlier copy of the app — and reopen it. |
| **"could not start its analysis backend"** | The bundled backend failed to launch. Reinstall ML-Morph Web if restarting does not help. |
| **"backend stopped unexpectedly"** | The backend exited mid-session. Restart ML-Morph Web. |

The desktop data folder is `~/Library/Application Support/AutoMorph` on macOS,
`%APPDATA%\AutoMorph` on Windows, and `$XDG_DATA_HOME/AutoMorph` (by default
`~/.local/share/AutoMorph`) on Linux; `AUTOMORPH_DATA_DIR` overrides it. To let
something other than ML-Morph Web’s own window reach the desktop backend — a
browser tab, or another tool on the same machine — list its origin in a file
called `cors-origins.txt` in that folder. It holds one origin per line, `#`
starts a comment, and commas separate several origins on a line. The file must
be plain UTF-8 text — an unreadable file is ignored. Origins listed there are
added to ML-Morph Web’s own window origins, which stay allowed either way, so an
override can never lock the app out of its own backend. The
`AUTOMORPH_CORS_ORIGINS` environment variable is read instead of the file when
it is set.

## ⚠️ Known Issues and Limitations

### Production Deployment

1. **Predictor File**: Models are required but not included in the repository due to their size. They must be downloaded separately.
2. **Cold Start Issues**: Containers or processes may experience cold start delays. The initial load of the application might take up to a minute due to the size of the ML models being loaded.
3. **Processing Large Files**: Your server tier/instance size should have sufficient RAM for processing multiple or large X-ray images. Up to 8 GB of RAM is recommended.


### Desktop releases

Desktop downloads are published on the [GitHub releases page](https://github.com/Human-Augment-Analytics/LizardMorph/releases)
under the current application name **ML-Morph Web** (formerly AutoMorph and LizardMorph).

Before tagging a stable release, update the root, frontend and Electron package
versions and their lockfiles, plus `src-tauri/tauri.conf.json`, `Cargo.toml` and
`Cargo.lock`. Run `python3 scripts/check-release-version.py vX.Y.Z` with Python
3.11 or newer. CI rejects a tag or manual release version that disagrees with
any of those versions. Manual builds use the selected workflow ref and attach
the draft release to that exact commit.

The Electron workflow installs the native dependency versions in
`electron/requirements-build.txt`, checks their imports, builds the backend,
and runs `scripts/smoke-desktop-export.py` against the frozen executable on each
platform before packaging an installer. This check uploads two specimens,
exercises prediction and CSV generation, exports edited TPS landmarks and
annotated PNGs, and verifies the downloaded ZIP. All test data lives in a
temporary directory. To run it against source, use
`python scripts/smoke-desktop-export.py --source` in an environment with the
backend dependencies and the published model bundle installed.

A successful workflow creates a **draft** with all platform installers. Check
the exact build run, installer versions and export checks before publishing the
draft as the latest release. A draft is not visible to public downloaders.
Do not relabel old installers or replace an existing version tag.
