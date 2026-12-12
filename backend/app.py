import multiprocessing
import os
import sys
from dotenv import load_dotenv

if __name__ == "__main__":
    # PyInstaller child processes must be dispatched before importing the
    # Flask application, otherwise multiprocessing helpers try to start a
    # second backend server on port 3005.
    multiprocessing.freeze_support()

if not getattr(sys, "frozen", False):
    load_dotenv()

# Server-side ID OCR loads EasyOCR/torch and can OOM low-RAM hosts; set ENABLE_ID_OCR=false to skip.
ENABLE_ID_OCR = os.getenv("ENABLE_ID_OCR", "true").lower() in ("1", "true", "yes")
id_extractor = None
if ENABLE_ID_OCR:
    try:
        if __package__:
            from backend import id_extractor as _id_extractor_mod
        else:
            import id_extractor as _id_extractor_mod

        id_extractor = _id_extractor_mod
    except ImportError:
        id_extractor = None

if __package__:
    from backend import card_reader, predictor_library, utils, visual_individual_performance, xray_preprocessing
    from backend.export_handler import ExportHandler
    from backend.session_manager import SessionManager
else:
    import card_reader
    import predictor_library
    import utils
    import visual_individual_performance
    import xray_preprocessing
    from export_handler import ExportHandler
    from session_manager import SessionManager

import copy
import hmac
import hashlib
import subprocess
import json
import math
import numpy as np
import cv2
import xml.etree.ElementTree as ET
from flask import Flask, jsonify, request, send_from_directory, send_file, session
from flask_cors import CORS, cross_origin
from werkzeug.utils import secure_filename
from base64 import b64encode
import time
import logging
import shutil
import psutil
import threading
import uuid
try:
    from backend.production_selection import ProductionSelectionError, new_session_pin, select_model
except ImportError:
    from production_selection import ProductionSelectionError, new_session_pin, select_model
from urllib.parse import quote

def cleanup_frozen_temp_dir():
    if not getattr(sys, "frozen", False):
        return False
    meipass = getattr(sys, "_MEIPASS", None)
    if not meipass or not os.path.basename(meipass).startswith("_MEI"):
        return False
    shutil.rmtree(meipass, ignore_errors=True)
    return True


def watch_parent_process():
    parent_pid = os.getenv("AUTOMORPH_PARENT_PID")
    if not parent_pid:
        return
    try:
        parent_pid_value = int(parent_pid)
    except ValueError:
        return

    def monitor():
        while psutil.pid_exists(parent_pid_value):
            time.sleep(1)
        cleanup_frozen_temp_dir()
        os._exit(0)

    threading.Thread(target=monitor, name="automorph-parent-watchdog", daemon=True).start()

try:
    from backend.storage.db import DatabaseManager
    from backend.storage.repository import ModelRegistryRepository, ProjectRepository
    from backend.domain.models import Manifest, DetectorConfig, ClassConfig, LandmarkSchemaConfig
    from backend.inference.engine import GenericPipelineEngine
    from backend.training.orchestration import TrainingBusyError, TrainingOrchestrator
    from backend.training.runner import validate_training_dataset
    from backend.datasets.canonical import CanonicalDataset
    from backend.datasets.importers import TPSImporter, DlibXMLImporter
    from backend.datasets.package import parse_dataset_package, padded_preview
except ImportError:
    from storage.db import DatabaseManager
    from storage.repository import ModelRegistryRepository, ProjectRepository
    from domain.models import Manifest, DetectorConfig, ClassConfig, LandmarkSchemaConfig
    from inference.engine import GenericPipelineEngine
    from training.orchestration import TrainingBusyError, TrainingOrchestrator
    from training.runner import validate_training_dataset
    from datasets.canonical import CanonicalDataset
    from datasets.importers import TPSImporter, DlibXMLImporter
    from datasets.package import parse_dataset_package, padded_preview


# prometheus_client is optional in some environments (e.g. minimal installs, tests)
try:
    from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
except Exception:  # pragma: no cover
    Counter = Histogram = Gauge = None
    generate_latest = None
    CONTENT_TYPE_LATEST = "text/plain"

# Load ENV variables (dotenv already applied at module start for ENABLE_ID_OCR / id_extractor)
frontend_dir = os.getenv("FRONTEND_DIR", "../frontend/dist")
session_dir = os.getenv("SESSION_DIR", "sessions")

# PyInstaller sets sys.frozen and sys._MEIPASS when running as a bundle
if getattr(sys, 'frozen', False):
    BASE_DIR = sys._MEIPASS
    os.environ.setdefault("YOLO_BASE_MODEL", os.path.join(BASE_DIR, "yolov8n-obb.pt"))
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def get_runtime_root():
    configured_root = os.getenv("AUTOMORPH_DATA_DIR")
    if configured_root:
        return os.path.abspath(os.path.expanduser(configured_root))
    if sys.platform == "darwin":
        return os.path.expanduser("~/Library/Application Support/AutoMorph")
    if sys.platform == "win32":
        return os.path.join(os.getenv("APPDATA", os.path.expanduser("~")), "AutoMorph")
    return os.path.join(
        os.getenv("XDG_DATA_HOME", os.path.expanduser("~/.local/share")),
        "AutoMorph",
    )

RUNTIME_ROOT = get_runtime_root() if getattr(sys, 'frozen', False) else os.getcwd()


def get_bind_host():
    if getattr(sys, "frozen", False) or os.getenv("AUTOMORPH_PARENT_PID"):
        return "127.0.0.1"
    return "0.0.0.0"


DESKTOP_WEBVIEW_ORIGINS = [
    "tauri://localhost",
    "http://tauri.localhost",
    "https://tauri.localhost",
]


CORS_ORIGINS_FILE = "cors-origins.txt"


def parse_cors_origins(raw):
    origins = []
    for line in (raw or "").splitlines():
        for origin in line.split("#", 1)[0].split(","):
            origin = origin.strip()
            if origin:
                origins.append(origin)
    if not origins:
        return None
    return "*" if "*" in origins else origins


def read_cors_origins_override():
    """Read the desktop CORS allowlist from a file in the runtime data root."""
    try:
        with open(os.path.join(RUNTIME_ROOT, CORS_ORIGINS_FILE), encoding="utf-8") as handle:
            return parse_cors_origins(handle.read())
    except (OSError, ValueError):
        return None


def get_cors_origins():
    configured = parse_cors_origins(os.getenv("AUTOMORPH_CORS_ORIGINS"))
    if get_bind_host() != "127.0.0.1":
        return configured or "*"
    override = configured or read_cors_origins_override()
    if override == "*":
        return "*"
    return list(DESKTOP_WEBVIEW_ORIGINS) + [
        origin for origin in (override or []) if origin not in DESKTOP_WEBVIEW_ORIGINS
    ]


def get_model_path(relative_path):
    if relative_path is None:
        return None
    if getattr(sys, 'frozen', False):
        # In frozen mode, models are bundled relative to _MEIPASS
        # Strip leading ../ since paths like "../models/..." need to become "models/..."
        import re
        clean = re.sub(r'^(\.\./)+', '', relative_path)
        clean = re.sub(r'^\./', '', clean)
        return os.path.join(BASE_DIR, clean)
    return os.path.abspath(os.path.join(BASE_DIR, relative_path))


def get_runtime_path(name):
    configured = os.getenv("AUTOMORPH_DATA_DIR")
    if configured:
        root = os.path.abspath(os.path.expanduser(configured))
    elif sys.platform == "darwin":
        root = os.path.expanduser("~/Library/Application Support/AutoMorph")
    elif os.name == "nt":
        root = os.path.join(os.getenv("APPDATA", os.path.expanduser("~")), "AutoMorph")
    else:
        root = os.path.join(
            os.getenv("XDG_DATA_HOME", os.path.expanduser("~/.local/share")),
            "automorph",
        )
    path = os.path.join(root, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def start_app_parent_watchdog():
    """Exit a bundled backend if its desktop-app parent disappears."""
    expected_parent = os.getenv("AUTOMORPH_PARENT_PID")
    if not expected_parent:
        return
    try:
        parent_pid = int(expected_parent)
    except ValueError:
        logger.warning("Ignoring invalid AUTOMORPH_PARENT_PID=%r", expected_parent)
        return

    def watch_parent():
        while psutil.pid_exists(parent_pid):
            time.sleep(1)
        logger.warning("AutoMorph parent process %s exited; stopping backend", parent_pid)
        os._exit(0)

    threading.Thread(
        target=watch_parent,
        name="automorph-parent-watchdog",
        daemon=True,
    ).start()


def safe_client_filename(value):
    """Return a basename safe for use inside a session directory."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("A valid filename is required.")
    basename = value.replace("\\", "/").rsplit("/", 1)[-1]
    if not basename or basename in (".", "..") or len(basename) > 255 or "/" in basename or "\x00" in basename:
        raise ValueError("Invalid filename.")
    return basename

# Global predictor library (Free mode)
if getattr(sys, 'frozen', False) and not os.getenv("PREDICTOR_LIBRARY_DIR"):
    PREDICTOR_LIBRARY_DIR = os.path.join(RUNTIME_ROOT, "models", "custom_predictors")
else:
    PREDICTOR_LIBRARY_DIR = get_model_path(
        os.getenv("PREDICTOR_LIBRARY_DIR", "../models/custom_predictors")
    )
PREDICTOR_LIBRARY_INDEX = os.path.join(PREDICTOR_LIBRARY_DIR, "predictors.json")
PREDICTOR_LIBRARY_FILES = os.path.join(PREDICTOR_LIBRARY_DIR, "files")

IS_HOSTED = (os.getenv("AUTOMORPH_HOSTED") or os.getenv("LIZARDMORPH_HOSTED", "false")).lower() in ("true", "1", "yes")
if IS_HOSTED:
    PREDICTOR_MAX_BYTES = int(os.getenv("PREDICTOR_MAX_BYTES", str(100 * 1024 * 1024)))
    TRAINING_MAX_BYTES = int(os.getenv("TRAINING_MAX_BYTES", str(512 * 1024 * 1024)))
else:
    PREDICTOR_MAX_BYTES = int(os.getenv("PREDICTOR_MAX_BYTES", str(10 * 1024 * 1024 * 1024)))  # 10GB
    TRAINING_MAX_BYTES = int(os.getenv("TRAINING_MAX_BYTES", str(1024 * 1024 * 1024)))

# Model files for different view types
DORSAL_PREDICTOR_FILE = get_model_path(os.getenv("DORSAL_PREDICTOR_FILE", "../models/lizard-x-ray/dorsal_predictor_clahe_best.dat"))
SCALE_PREDICTOR_FILE = get_model_path(os.getenv("SCALE_PREDICTOR_FILE", "../models/lizard-x-ray/scale_predictor_clahe.dat"))
LATERAL_PREDICTOR_FILE = get_model_path(os.getenv("LATERAL_PREDICTOR_FILE", "../models/lizard-x-ray/lateral_predictor_auto.dat"))
TOEPADS_PREDICTOR_FILE = get_model_path(os.getenv("TOEPADS_PREDICTOR_FILE", "./toepads_predictor_auto.dat"))
CUSTOM_PREDICTOR_FILE = get_model_path(os.getenv("CUSTOM_PREDICTOR_FILE", "./custom_predictor_auto.dat"))

# Detector files for different view types (dlib fhog object detectors)
DORSAL_DETECTOR_FILE = get_model_path(os.getenv("DORSAL_DETECTOR_FILE")) if os.getenv("DORSAL_DETECTOR_FILE") else None
LATERAL_DETECTOR_FILE = get_model_path(os.getenv("LATERAL_DETECTOR_FILE")) if os.getenv("LATERAL_DETECTOR_FILE") else None
TOEPADS_DETECTOR_FILE = get_model_path(os.getenv("TOEPADS_DETECTOR_FILE")) if os.getenv("TOEPADS_DETECTOR_FILE") else None
CUSTOM_DETECTOR_FILE = get_model_path(os.getenv("CUSTOM_DETECTOR_FILE")) if os.getenv("CUSTOM_DETECTOR_FILE") else None

def _default_yolo_model():
    int8_path = get_model_path("../models/lizard-toe-pad/yolo_obb_6class_h7_int8.onnx")
    if os.path.exists(int8_path):
        return int8_path
    return get_model_path("../models/lizard-toe-pad/yolo_obb_6class_h7.onnx")

# Lizard Toepad model files
# YOLO-OBB 6-class model: bot_finger, bot_toe (use flip inference for up_finger, up_toe)
TOEPAD_YOLO_MODEL = get_model_path(os.getenv("TOEPAD_YOLO_MODEL")) if os.getenv("TOEPAD_YOLO_MODEL") else _default_yolo_model()
TOEPAD_TOE_PREDICTOR = get_model_path(os.getenv("TOEPAD_TOE_PREDICTOR", "../models/lizard-toe-pad/ml_morph_best.dat"))
TOEPAD_SCALE_PREDICTOR = get_model_path(os.getenv("TOEPAD_SCALE_PREDICTOR", "../models/lizard-toe-pad/lizard_scale.dat"))
TOEPAD_FINGER_PREDICTOR = get_model_path(os.getenv("TOEPAD_FINGER_PREDICTOR", "../models/lizard-toe-pad/ml_morph_best.dat"))
ID_EXTRACTOR_MODEL = get_model_path(os.getenv("ID_EXTRACTOR_MODEL")) if os.getenv("ID_EXTRACTOR_MODEL") else _default_yolo_model()



# Default predictor file (fallback)
predictor_file = get_model_path(os.getenv("PREDICTOR_FILE", "../models/lizard-x-ray/dorsal_predictor_clahe_best.dat"))

# Initialize SQLite Meta-Store, Repository, and Generic Pipeline Engine
if getattr(sys, "frozen", False) and not os.getenv("DB_PATH"):
    DB_PATH = get_runtime_path("lizardmorph.db")
else:
    DB_PATH = get_model_path(os.getenv("DB_PATH", "lizardmorph.db"))
db_mgr = DatabaseManager(DB_PATH)
db_mgr.init_db()

MODELS_DIR = get_model_path(os.getenv("MODELS_DIR", "../models"))
if getattr(sys, "frozen", False) and not os.getenv("RUNS_DIR"):
    RUNS_DIR = get_runtime_path("runs")
else:
    RUNS_DIR = get_model_path(os.getenv("RUNS_DIR", "../runs"))
model_registry_repo = ModelRegistryRepository(
    db_mgr, models_dir=MODELS_DIR, runs_dir=RUNS_DIR
)
if os.getenv("WEB_MODEL_STATE_PATH"):
    # Old sessions retain old releases on disk; do not retain every release's
    # ONNX/dlib objects indefinitely in the long-lived hosted process.
    os.environ.setdefault("MODEL_DETECTOR_CACHE_LIMIT", "1")
    os.environ.setdefault("MODEL_PREDICTOR_CACHE_LIMIT", "4")
generic_pipeline_engine = GenericPipelineEngine(model_registry_repo, models_dir=MODELS_DIR)
project_repo = ProjectRepository(db_mgr)
training_orchestrator = (
    None
    if "--run-training-job" in sys.argv
    else TrainingOrchestrator(runs_dir=RUNS_DIR, db_path=DB_PATH)
)


def record_model_provenance(session_data, filename, manifest, image_path):
    with open(image_path, "rb") as source:
        input_sha256 = hashlib.sha256(source.read()).hexdigest()
    record = {
        "model_id": manifest.id,
        "registry": manifest.evaluation.get("registry"),
        "manifest": manifest.to_dict(),
        "input_sha256": input_sha256,
    }
    path = os.path.join(session_data["outputs_folder"], f"{filename}.model.json")
    with open(path, "w", encoding="utf-8") as output:
        json.dump(record, output, indent=2)
    return record


def resolve_inference_model(model_id):
    """Return a manifest and artifact base directory for a selectable model."""
    model_version = model_registry_repo.get_model_version(model_id)
    if model_version:
        return model_version.manifest, os.path.dirname(RUNS_DIR)

    # Run IDs are generated internally, but still guard filesystem lookups from
    # path traversal when a model_id comes from a request.
    if model_id and os.path.basename(model_id) == model_id and model_id not in (".", ".."):
        for run_name in (f"job_{model_id}", model_id):
            job_manifest_path = os.path.join(RUNS_DIR, run_name, "manifest.json")
            if os.path.exists(job_manifest_path):
                try:
                    with open(job_manifest_path, "r", encoding="utf-8") as manifest_file:
                        return Manifest.from_dict(json.load(manifest_file)), os.path.dirname(RUNS_DIR)
                except Exception as err:
                    logger.warning(f"Failed loading job manifest {job_manifest_path}: {err}")

    # Predictor-library entries are also exposed as model cards by /api/models.
    predictor_meta = predictor_library.get_predictor(PREDICTOR_LIBRARY_INDEX, model_id)
    if predictor_meta:
        predictor_path = predictor_library.resolve_predictor_path(
            PREDICTOR_LIBRARY_FILES, predictor_meta
        )
        manifest = Manifest(
            schema_version=1,
            id=predictor_meta.id,
            name=predictor_meta.display_name,
            description="Custom predictor model",
            detector=DetectorConfig(artifact="", geometry="aabb", confidence=0.25),
            classes=[
                ClassConfig(
                    id=0,
                    name="custom",
                    landmark_schema="custom",
                    predictor=predictor_path,
                    crop_padding=0.0,
                )
            ],
            landmark_schemas={
                "custom": LandmarkSchemaConfig(
                    points=[f"pt_{i}" for i in range(predictor_meta.num_parts or 0)]
                )
            },
        )
        return manifest, PREDICTOR_LIBRARY_FILES

    return None, None


def generic_predictions_to_annotations(predictions):
    """Convert generic engine predictions into the existing frontend schema."""
    coords = []
    bounding_boxes = []
    point_id = 0
    for prediction in predictions:
        landmarks = prediction.get("landmarks", [])
        landmark_start_index = point_id
        for landmark in landmarks:
            coords.append(
                {"x": landmark["x"], "y": landmark["y"], "id": point_id}
            )
            point_id += 1

        obb = prediction.get("obb", [])
        if len(obb) >= 4:
            corners = prediction.get("corners")
            if corners is None and len(obb) >= 5:
                rect = ((float(obb[0]), float(obb[1])), (float(obb[2]), float(obb[3])), float(obb[4]))
                corners = cv2.boxPoints(rect)
            corner_points = [] if corners is None else np.asarray(corners)
            bounding_boxes.append(
                {
                    "label": prediction.get("class_name", "object"),
                    "left": obb[0] - obb[2] / 2,
                    "top": obb[1] - obb[3] / 2,
                    "width": obb[2],
                    "height": obb[3],
                    "landmark_start_index": landmark_start_index,
                    "landmark_count": len(landmarks),
                    "confidence": prediction.get("confidence"),
                    "obb_corners": [
                        {"x": float(point[0]), "y": float(point[1])}
                        for point in corner_points
                    ],
                }
            )
    return coords, bounding_boxes


def register_built_in_legacy_models(repo: ModelRegistryRepository):
    dorsal_manifest = Manifest(
        schema_version=1,
        id="lizard-dorsal-v1",
        name="Lizard Dorsal X-Ray Model",
        description="Built-in legacy dorsal model for dorsal lizard X-rays",
        detector=DetectorConfig(artifact="", geometry="obb", confidence=0.25, iou=0.45),
        classes=[
            ClassConfig(
                id=0,
                name="dorsal",
                landmark_schema="dorsal",
                predictor="lizard-x-ray/dorsal_predictor_clahe_best.dat",
                crop_padding=0.0,
            )
        ],
        landmark_schemas={
            "dorsal": LandmarkSchemaConfig(points=[f"point_{i}" for i in range(34)])
        },
    )
    repo.register_model_bundle("built-in", dorsal_manifest)

    lateral_manifest = Manifest(
        schema_version=1,
        id="lizard-lateral-v1",
        name="Lizard Lateral X-Ray Model",
        description="Built-in legacy lateral model for lateral lizard X-rays",
        detector=DetectorConfig(artifact="", geometry="obb", confidence=0.25, iou=0.45),
        classes=[
            ClassConfig(
                id=0,
                name="lateral",
                landmark_schema="lateral",
                predictor="lizard-x-ray/lateral_predictor_auto.dat",
                crop_padding=0.0,
            )
        ],
        landmark_schemas={
            "lateral": LandmarkSchemaConfig(points=[f"point_{i}" for i in range(9)])
        },
    )
    repo.register_model_bundle("built-in", lateral_manifest)

    toepad_manifest = Manifest(
        schema_version=1,
        id="lizard-toepad-v1",
        name="Lizard Toepad Model",
        description="Built-in legacy toepad model using YOLO OBB detector and ML-Morph predictor",
        detector=DetectorConfig(
            artifact="lizard-toe-pad/yolo_obb_6class_h7_int8.onnx",
            geometry="obb",
            confidence=0.25,
            iou=0.45,
        ),
        classes=[
            ClassConfig(
                id=0,
                name="up_finger",
                landmark_schema="toepad",
                predictor="lizard-toe-pad/ml_morph_best.dat",
                crop_padding=0.3,
            ),
            ClassConfig(
                id=1,
                name="up_toe",
                landmark_schema="toepad",
                predictor="lizard-toe-pad/ml_morph_best.dat",
                crop_padding=0.3,
            ),
            ClassConfig(
                id=2,
                name="bot_finger",
                landmark_schema="toepad",
                predictor="lizard-toe-pad/ml_morph_best.dat",
                crop_padding=0.3,
            ),
            ClassConfig(
                id=3,
                name="bot_toe",
                landmark_schema="toepad",
                predictor="lizard-toe-pad/ml_morph_best.dat",
                crop_padding=0.3,
            ),
        ],
        landmark_schemas={
            "toepad": LandmarkSchemaConfig(points=[f"point_{i}" for i in range(9)])
        },
    )
    repo.register_model_bundle("built-in", toepad_manifest)


register_built_in_legacy_models(model_registry_repo)


# Webhook configuration
WEBHOOK_SECRET = os.getenv("WEBHOOK_SECRET", "your-webhook-secret-here")
REPO_NAME = os.getenv("REPO_NAME", "AutoMorph")
MAIN_BRANCH = os.getenv("MAIN_BRANCH", "main")
VERIFY_SIGNATURE = os.getenv("VERIFY_SIGNATURE", "true").lower() == "true"

# Allowed image extensions
valid_extensions = [".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"]

# Thread-safe dictionary to keep track of training jobs
TRAINING_JOBS = {}
TRAINING_JOBS_LOCK = threading.Lock()
PREDICTOR_INDEX_LOCK = threading.Lock()

# Global semaphore for serializing training execution (max 1 concurrency)
TRAINING_SEMAPHORE = threading.Semaphore(1)

# Persistent file-based job store
JOBS_DIR = os.path.join(RUNTIME_ROOT, "sessions", "jobs")

def save_job_status(job_id, status_dict):
    try:
        os.makedirs(JOBS_DIR, exist_ok=True)
        job_file = os.path.join(JOBS_DIR, f"job_{job_id}.json")
        temp_file = f"{job_file}.{threading.get_ident()}.tmp"
        with open(temp_file, "w", encoding="utf-8") as f:
            json.dump(status_dict, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp_file, job_file)
    except Exception as e:
        logger.error(f"Error saving job status for {job_id}: {e}")

def load_job_status(job_id):
    job_file = os.path.join(JOBS_DIR, f"job_{job_id}.json")
    if not os.path.exists(job_file):
        return None
    try:
        with open(job_file, "r") as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"Error loading job status for {job_id}: {e}")
        return None

def prune_old_jobs(max_age_seconds=3600):
    try:
        if not os.path.exists(JOBS_DIR):
            return
        now = time.time()
        for filename in os.listdir(JOBS_DIR):
            if filename.startswith("job_") and filename.endswith(".json"):
                filepath = os.path.join(JOBS_DIR, filename)
                try:
                    with open(filepath, "r") as f:
                        data = json.load(f)
                    if data.get("status") in ("completed", "failed"):
                        created_at = data.get("created_at", 0)
                        if now - created_at > max_age_seconds:
                            os.remove(filepath)
                except Exception:
                    pass
    except Exception as e:
        logger.error(f"Error pruning old jobs: {e}")


# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)
logger.info(
    "ID OCR (extract_id): %s",
    "enabled" if id_extractor is not None else "disabled (ENABLE_ID_OCR=false or import failed)",
)
logger.info(f"Default predictor file: {predictor_file}")
logger.info(f"Dorsal predictor file: {DORSAL_PREDICTOR_FILE}")
logger.info(f"Lateral predictor file: {LATERAL_PREDICTOR_FILE}")
logger.info(f"Toepads predictor file: {TOEPADS_PREDICTOR_FILE}")
logger.info(f"Custom predictor file: {CUSTOM_PREDICTOR_FILE}")
logger.info(f"Dorsal detector file: {DORSAL_DETECTOR_FILE}")
logger.info(f"Lateral detector file: {LATERAL_DETECTOR_FILE}")
logger.info(f"Toepads detector file: {TOEPADS_DETECTOR_FILE}")
logger.info(f"Custom detector file: {CUSTOM_DETECTOR_FILE}")
logger.info(f"Toepad YOLO model: {TOEPAD_YOLO_MODEL}")
logger.info(f"Toepad toe predictor: {TOEPAD_TOE_PREDICTOR}")
logger.info(f"Toepad scale predictor: {TOEPAD_SCALE_PREDICTOR}")
logger.info(f"Toepad finger predictor: {TOEPAD_FINGER_PREDICTOR}")

# Cache YOLO model at startup to avoid reloading on each request
_cached_yolo_model = None
_yolo_model_lock = threading.Lock()


def _ort_detector(path):
    # Match utils.py's import so its isinstance check also works under flask --app.
    if __package__:
        from .ort_inference import OrtYoloDetector
    else:
        from ort_inference import OrtYoloDetector
    return OrtYoloDetector(path)


def _load_yolo_model():
    if not TOEPAD_YOLO_MODEL or not os.path.exists(TOEPAD_YOLO_MODEL):
        return None
    use_ort = os.environ.get("USE_ORT_QUANTIZED", "").lower() in ("true", "1", "yes")
    if use_ort:
        base, ext = os.path.splitext(TOEPAD_YOLO_MODEL)
        int8_path = f"{base}_int8{ext}"
        if os.path.exists(int8_path):
            logger.info(f"Loading ORT INT8 model: {int8_path}")
            model = _ort_detector(int8_path)
            logger.info("ORT INT8 model loaded and cached")
            return model
        logger.warning(f"INT8 model not found at {int8_path}, falling back")
    try:
        from ultralytics import YOLO
        logger.info(f"Loading YOLO model: {TOEPAD_YOLO_MODEL}")
        model = YOLO(TOEPAD_YOLO_MODEL, task="obb")
        logger.info("YOLO model loaded and cached")
        return model
    except ImportError:
        logger.info(f"ultralytics not available, using ORT: {TOEPAD_YOLO_MODEL}")
        model = _ort_detector(TOEPAD_YOLO_MODEL)
        logger.info("ORT YOLO model loaded and cached")
        return model


def get_cached_yolo_model():
    """Get cached YOLO model, loading it on first call.

    Uses OrtYoloDetector (INT8 quantized) if USE_ORT_QUANTIZED=true,
    falls back to OrtYoloDetector with the standard model if ultralytics
    is not available (e.g. in packaged desktop builds, which exclude ultralytics).
    """
    global _cached_yolo_model
    if _cached_yolo_model is not None:
        return _cached_yolo_model
    with _yolo_model_lock:
        if _cached_yolo_model is None:
            _cached_yolo_model = _load_yolo_model()
        return _cached_yolo_model

_cached_id_model = None
_id_model_lock = threading.Lock()


def _load_id_model():
    if not ID_EXTRACTOR_MODEL or not os.path.exists(ID_EXTRACTOR_MODEL):
        return None
    from ultralytics import YOLO
    logger.info(f"Loading ID extractor model: {ID_EXTRACTOR_MODEL}")
    model = YOLO(ID_EXTRACTOR_MODEL, task="obb")
    logger.info("ID extractor model loaded and cached")
    return model


def get_cached_id_model():
    """Get cached ID extractor YOLO model, loading it on first call."""
    global _cached_id_model
    if _cached_id_model is not None:
        return _cached_id_model
    with _id_model_lock:
        if _cached_id_model is None:
            _cached_id_model = _load_id_model()
        return _cached_id_model

# Cache dlib predictors at startup to avoid reloading on each request
_cached_dlib_predictors = None
_dlib_predictors_lock = threading.Lock()


def _load_dlib_predictors():
    predictors = {}
    try:
        import dlib
        if DORSAL_PREDICTOR_FILE and os.path.exists(DORSAL_PREDICTOR_FILE):
            logger.info(f"Loading dorsal predictor: {DORSAL_PREDICTOR_FILE}")
            predictors['dorsal'] = dlib.shape_predictor(DORSAL_PREDICTOR_FILE)
        if SCALE_PREDICTOR_FILE and os.path.exists(SCALE_PREDICTOR_FILE):
            logger.info(f"Loading scale predictor: {SCALE_PREDICTOR_FILE}")
            predictors['scale'] = dlib.shape_predictor(SCALE_PREDICTOR_FILE)
        if TOEPAD_TOE_PREDICTOR and os.path.exists(TOEPAD_TOE_PREDICTOR):
            logger.info(f"Loading toe predictor: {TOEPAD_TOE_PREDICTOR}")
            predictors['toe'] = dlib.shape_predictor(TOEPAD_TOE_PREDICTOR)
        if TOEPAD_FINGER_PREDICTOR and os.path.exists(TOEPAD_FINGER_PREDICTOR):
            logger.info(f"Loading finger predictor: {TOEPAD_FINGER_PREDICTOR}")
            predictors['finger'] = dlib.shape_predictor(TOEPAD_FINGER_PREDICTOR)
        logger.info(f"Dlib predictors loaded and cached: {list(predictors.keys())}")
    except ImportError:
        logger.warning("dlib not installed, skipping predictor caching")
    return predictors


def get_cached_dlib_predictors():
    """Get cached dlib predictors, loading them on first call."""
    global _cached_dlib_predictors
    if _cached_dlib_predictors is not None:
        return _cached_dlib_predictors
    with _dlib_predictors_lock:
        if _cached_dlib_predictors is None:
            _cached_dlib_predictors = _load_dlib_predictors()
        return _cached_dlib_predictors


def _supplement_client_annotations_with_yolo(client_ann, image_path, yolo_model):
    """Supplement client annotations with backend YOLO detections for ruler/id.

    The frontend ONNX model may not detect all classes (e.g., ruler, id).
    This function runs the backend YOLO model and adds any missing ruler/id
    detections to the client annotations.
    """
    if not yolo_model:
        return client_ann

    bounding_boxes = client_ann.get("bounding_boxes", [])
    has_ruler = any(
        "ruler" in b.get("label", "").lower() or "scale" in b.get("label", "").lower()
        for b in bounding_boxes
    )
    has_id = any(b.get("label", "").lower() == "id" for b in bounding_boxes)

    if has_ruler and has_id:
        return client_ann

    try:
        import numpy as np
        from PIL import Image as PILImage

        PILImage.MAX_IMAGE_PIXELS = None
        img_pil = PILImage.open(image_path)
        if img_pil.mode != "RGB":
            img_pil = img_pil.convert("RGB")
        img_bgr = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
        h_img, w_img = img_bgr.shape[:2]

        YOLO_MAX_DIM = 4096
        max_dim = max(w_img, h_img)
        if max_dim > YOLO_MAX_DIM:
            ds = YOLO_MAX_DIM / max_dim
            small = cv2.resize(img_bgr, (int(w_img * ds), int(h_img * ds)), interpolation=cv2.INTER_AREA)
        else:
            small = img_bgr
            ds = 1.0
        inv_scale = 1.0 / ds

        small_rgb = PILImage.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        results = yolo_model(small_rgb, conf=0.25, imgsz=1280, device="cpu", verbose=False)
        res = results[0]

        if res.obb is None or len(res.obb) == 0:
            return client_ann

        names = res.names
        added = []
        for idx in range(len(res.obb)):
            cls_name = names[int(res.obb.cls[idx].item())]
            det_conf = float(res.obb.conf[idx].item())
            corners_small = res.obb.xyxyxyxy[idx].cpu().numpy().astype(np.float32)
            corners = corners_small * inv_scale

            is_ruler = "ruler" in cls_name.lower() or "scale" in cls_name.lower()
            is_id = cls_name.lower() == "id"

            if (is_ruler and not has_ruler) or (is_id and not has_id):
                xs = corners[:, 0]
                ys = corners[:, 1]
                obb_wh = tuple(res.obb.xywhr[idx].tolist()[2:4])
                bb = {
                    "left": float(xs.min()),
                    "top": float(ys.min()),
                    "width": float(max(obb_wh[0], obb_wh[1]) * inv_scale),
                    "height": float(min(obb_wh[0], obb_wh[1]) * inv_scale),
                    "label": cls_name.lower(),
                    "confidence": det_conf,
                    "obb_corners": [{"x": float(c[0]), "y": float(c[1])} for c in corners],
                }
                added.append(bb)
                if is_ruler:
                    has_ruler = True
                if is_id:
                    has_id = True

        if added:
            logger.info(f"Supplemented client annotations with {len(added)} backend YOLO detections: {[b['label'] for b in added]}")
            bounding_boxes = list(bounding_boxes) + added
            client_ann = dict(client_ann)
            client_ann["bounding_boxes"] = bounding_boxes

    except Exception as e:
        logger.warning(f"Failed to supplement client annotations with YOLO: {e}")

    return client_ann


app = Flask(__name__)

# Configure Flask session
app.secret_key = os.getenv("SECRET_KEY", "your-secret-key-change-in-production")
app.config["SESSION_TYPE"] = "filesystem"
if os.getenv("TESTING", "").lower() in ("1", "true", "yes"):
    app.config["TESTING"] = True


CORS_ORIGINS = get_cors_origins()
CORS_ALLOW_HEADERS = ["Content-Type", "X-Session-ID"]
CORS_METHODS = ["GET", "HEAD", "POST", "DELETE", "OPTIONS"]

app.config["CORS_ORIGINS"] = CORS_ORIGINS
app.config["CORS_ALLOW_HEADERS"] = CORS_ALLOW_HEADERS
app.config["CORS_METHODS"] = CORS_METHODS

CORS(app)

SESSIONS_FOLDER = os.path.join(RUNTIME_ROOT, session_dir)
UPLOAD_FOLDER = os.path.join(RUNTIME_ROOT, "upload")
COLOR_CONTRAST_FOLDER = os.path.join(RUNTIME_ROOT, "color_constrasted")
TPS_DOWNLOAD_FOLDER = os.path.join(RUNTIME_ROOT, "tps_download")
IMAGE_DOWNLOAD_FOLDER = os.path.join(RUNTIME_ROOT, "image_download")
INVERT_IMAGE_FOLDER = os.path.join(RUNTIME_ROOT, "invert_image")
OUTPUTS_FOLDER = os.path.join(RUNTIME_ROOT, "outputs")

app.config.update(
    SESSIONS_FOLDER=SESSIONS_FOLDER,
    UPLOAD_FOLDER=UPLOAD_FOLDER,
    COLOR_CONTRAST_FOLDER=COLOR_CONTRAST_FOLDER,
    TPS_DOWNLOAD_FOLDER=TPS_DOWNLOAD_FOLDER,
    IMAGE_DOWNLOAD_FOLDER=IMAGE_DOWNLOAD_FOLDER,
    INVERT_IMAGE_FOLDER=INVERT_IMAGE_FOLDER,
    OUTPUTS_FOLDER=OUTPUTS_FOLDER,
)

# Create folders if they don't exist
for folder in [
    SESSIONS_FOLDER,
    UPLOAD_FOLDER,
    COLOR_CONTRAST_FOLDER,
    TPS_DOWNLOAD_FOLDER,
    IMAGE_DOWNLOAD_FOLDER,
    INVERT_IMAGE_FOLDER,
    OUTPUTS_FOLDER,
]:
    if not os.path.exists(folder):
        os.makedirs(folder)

# Initialize the export handler and session manager
export_handler = ExportHandler(OUTPUTS_FOLDER)
session_manager = SessionManager(SESSIONS_FOLDER, runtime_root=RUNTIME_ROOT, production_pin_factory=new_session_pin)

# Initialize Prometheus metrics (no-op if prometheus_client missing)
if Counter and Histogram and Gauge:
    REQUEST_COUNT = Counter('http_requests_total', 'Total HTTP requests', ['method', 'endpoint', 'status'])
    REQUEST_LATENCY = Histogram('http_request_duration_seconds', 'HTTP request latency', ['method', 'endpoint'])
    CPU_USAGE = Gauge('cpu_usage_percent', 'CPU usage percentage')
    MEMORY_USAGE = Gauge('memory_usage_percent', 'Memory usage percentage')
    DISK_USAGE = Gauge('disk_usage_percent', 'Disk usage percentage')
else:
    REQUEST_COUNT = REQUEST_LATENCY = CPU_USAGE = MEMORY_USAGE = DISK_USAGE = None

# Background thread to update system metrics with memory optimization
def update_system_metrics():
    while True:
        try:
            # Use psutil with memory optimization
            cpu_percent = psutil.cpu_percent(interval=None)
            memory = psutil.virtual_memory()
            disk = psutil.disk_usage('/')
            
            if CPU_USAGE:
                CPU_USAGE.set(cpu_percent)
            if MEMORY_USAGE:
                MEMORY_USAGE.set(memory.percent)
            if DISK_USAGE:
                DISK_USAGE.set(disk.percent)
            
            # Force garbage collection after metrics update
            import gc
            gc.collect()
            
        except Exception as e:
            print(f"Error updating system metrics: {e}")
        time.sleep(30)  # Reduced frequency to save memory

# Start system metrics collection only if Prometheus is enabled
if CPU_USAGE or MEMORY_USAGE or DISK_USAGE:
    metrics_thread = threading.Thread(target=update_system_metrics, daemon=True)
    metrics_thread.start()

# Health check endpoint (desktop hosts poll it to detect backend readiness).
# supervisor_pid echoes AUTOMORPH_PARENT_PID so a desktop host can tell its own
# sidecar apart from an unrelated process that already holds the API port.
@app.route("/health", methods=["GET"])
def health_check():
    return {
        "status": "ok",
        "supervisor_pid": os.getenv("AUTOMORPH_PARENT_PID", ""),
    }, 200

# Prometheus metrics endpoint
@app.route('/metrics')
def metrics():
    if not generate_latest:
        return jsonify({"success": False, "error": "prometheus_client not installed"}), 501
    return generate_latest(), 200, {'Content-Type': CONTENT_TYPE_LATEST}

# System metrics endpoint
@app.route('/system/metrics')
def system_metrics():
    if not generate_latest:
        return jsonify({"success": False, "error": "prometheus_client not installed"}), 501
    return generate_latest(), 200, {'Content-Type': CONTENT_TYPE_LATEST}

# Decorator to track metrics for all endpoints
def track_metrics(f):
    def wrapper(*args, **kwargs):
        from flask import request
        start_time = time.time()
        try:
            response = f(*args, **kwargs)
            status = response[1] if isinstance(response, tuple) else 200
            if REQUEST_COUNT:
                REQUEST_COUNT.labels(method=request.method, endpoint=request.endpoint, status=status).inc()
            if REQUEST_LATENCY:
                REQUEST_LATENCY.labels(method=request.method, endpoint=request.endpoint).observe(time.time() - start_time)
            return response
        except Exception as e:
            if REQUEST_COUNT:
                REQUEST_COUNT.labels(method=request.method, endpoint=request.endpoint, status=500).inc()
            raise e
    wrapper.__name__ = f.__name__
    return wrapper

# Decorator to restrict system endpoints to localhost only
def localhost_only(f):
    def wrapper(*args, **kwargs):
        from flask import request, jsonify
        
        # Get the real client IP considering proxies
        client_ip = request.remote_addr
        
        # Check various headers for the real client IP
        x_forwarded_for = request.headers.get('X-Forwarded-For', '')
        x_real_ip = request.headers.get('X-Real-IP', '')
        
        # If we have forwarded headers, use the first IP
        if x_forwarded_for:
            client_ip = x_forwarded_for.split(',')[0].strip()
        elif x_real_ip:
            client_ip = x_real_ip
        
        # Only allow localhost IPs
        allowed_ips = ['127.0.0.1', 'localhost', '::1']
        
        if client_ip not in allowed_ips:
            return jsonify({"error": "Access denied - localhost only"}), 403
        
        return f(*args, **kwargs)
    wrapper.__name__ = f.__name__
    return wrapper

# System monitoring functions
def get_cpu_usage():
    """Get current CPU usage percentage"""
    try:
        return psutil.cpu_percent(interval=1)
    except Exception as e:
        logger.error(f"Error getting CPU usage: {e}")
        return 0

def get_memory_usage():
    """Get current memory usage percentage"""
    try:
        memory = psutil.virtual_memory()
        return memory.percent
    except Exception as e:
        logger.error(f"Error getting memory usage: {e}")
        return 0

def get_disk_usage():
    """Get current disk usage percentage"""
    try:
        disk = psutil.disk_usage('/')
        return (disk.used / disk.total) * 100
    except Exception as e:
        logger.error(f"Error getting disk usage: {e}")
        return 0

def get_system_info():
    """Get comprehensive system information"""
    try:
        memory = psutil.virtual_memory()
        return {
            'cpu_percent': get_cpu_usage(),
            'memory_percent': get_memory_usage(),
            'disk_percent': get_disk_usage(),
            'memory_available_gb': round(memory.available / (1024**3), 2),
            'memory_total_gb': round(memory.total / (1024**3), 2),
            'memory_used_gb': round(memory.used / (1024**3), 2),
            'cpu_count': psutil.cpu_count(),
            'load_average': psutil.getloadavg()
        }
    except Exception as e:
        logger.error(f"Error getting system info: {e}")
        return {}

def cleanup_memory():
    """Force memory cleanup"""
    try:
        import gc
        gc.collect()
        
        # Get memory info before and after cleanup
        memory_before = psutil.virtual_memory()
        gc.collect()
        memory_after = psutil.virtual_memory()
        
        freed_mb = (memory_before.used - memory_after.used) / (1024 * 1024)
        logger.info(f"Memory cleanup freed {freed_mb:.2f} MB")
        
        return freed_mb
    except Exception as e:
        logger.error(f"Error during memory cleanup: {e}")
        return 0


def get_session_id():
    """Get or create session ID for the current request."""
    session_id = request.headers.get("X-Session-ID")
    if not session_id:
        # Try to get from session cookie as fallback
        session_id = session.get("session_id")

    if session_id:
        try:
            session_id = str(uuid.UUID(str(session_id)))
        except (ValueError, TypeError, AttributeError):
            logger.warning("Ignoring an invalid session identifier")
            session_id = None

    if not session_id:
        # Create new session
        session_id = session_manager.create_session()
        session["session_id"] = session_id

    return session_id


def get_session_folders(session_id):
    """Get session-specific folder paths."""
    session_id = str(uuid.UUID(str(session_id)))
    session_data = session_manager.get_session(session_id)
    if not session_data:
        # Create session if it doesn't exist
        session_id = session_manager.create_session(session_id)
        session_data = session_manager.get_session(session_id)

    return session_data


def get_view_type_config(view_type):
    """
    Get the appropriate predictor file and detector file based on view type.
    
    Args:
        view_type (str): The view type (dorsal, lateral, toepads, toepad, custom)
        
    Returns:
        tuple: (predictor_file_path, detector_file_path, yolo_model_path)
               For non-toepad types, yolo_model_path will be None
    """
    view_type = view_type.lower() if view_type else "dorsal"
    
    if view_type == "dorsal":
        predictor_file = DORSAL_PREDICTOR_FILE
        detector_file = DORSAL_DETECTOR_FILE
        yolo_model = None
    elif view_type == "lateral":
        predictor_file = LATERAL_PREDICTOR_FILE
        detector_file = LATERAL_DETECTOR_FILE
        yolo_model = None
    elif view_type == "toepads":
        predictor_file = TOEPADS_PREDICTOR_FILE
        detector_file = TOEPADS_DETECTOR_FILE
        yolo_model = None
    elif view_type == "toepad":
        # For toepad, we use YOLO + dlib predictors
        # Default to toe predictor, but can be specified per request
        predictor_file = TOEPAD_TOE_PREDICTOR
        detector_file = None
        yolo_model = TOEPAD_YOLO_MODEL
    elif view_type == "custom":
        predictor_file = CUSTOM_PREDICTOR_FILE
        detector_file = CUSTOM_DETECTOR_FILE
        yolo_model = None
    elif view_type == "free":
        predictor_file = None
        detector_file = None
        yolo_model = None
    else:
        # Default to dorsal if unknown view type
        logger.warning(f"Unknown view type '{view_type}', using dorsal configuration")
        predictor_file = DORSAL_PREDICTOR_FILE
        detector_file = DORSAL_DETECTOR_FILE
        yolo_model = None
    
    logger.info(f"View type '{view_type}' configured with:")
    logger.info(f"  - Predictor file: {predictor_file}")
    logger.info(f"  - Detector file: {detector_file}")
    logger.info(f"  - YOLO model: {yolo_model}")
    
    return predictor_file, detector_file, yolo_model


def _create_minimal_xml(image_path, xml_output_path):
    """Create a minimal dlib XML dataset file for an image with an un-annotated full bounding box."""
    img = cv2.imread(image_path)
    h, w = img.shape[:2] if img is not None else (0, 0)
    xml_content = f'''<?xml version="1.0" ?>
<dataset>
   <name/>
   <comment/>
   <images>
      <image file="{image_path}">
         <box top="1" left="1" width="{w}" height="{h}"/>
      </image>
   </images>
</dataset>'''
    with open(xml_output_path, 'w') as f:
        f.write(xml_content)


@app.route("/predictors", methods=["GET"])
@app.route("/api/predictors", methods=["GET"])
@cross_origin()
@track_metrics
def list_predictors():
    try:
        with PREDICTOR_INDEX_LOCK:
            predictors = predictor_library.list_predictors(PREDICTOR_LIBRARY_INDEX)
        return (
            jsonify(
                {
                    "success": True,
                    "predictors": [
                        {
                            "id": p.id,
                            "display_name": p.display_name,
                            "stored_filename": p.stored_filename,
                            "uploaded_at": p.uploaded_at,
                            "size_bytes": p.size_bytes,
                            "num_parts": p.num_parts,
                            "test_accuracy": p.test_accuracy,
                        }
                        for p in predictors
                    ],
                }
            ),
            200,
        )
    except Exception as e:
        logger.error(f"Error listing predictors: {e}", exc_info=True)
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/predictors", methods=["POST"])
@app.route("/api/predictors", methods=["POST"])
@cross_origin()
@track_metrics
def upload_predictor():
    try:
        f = request.files.get("predictor")
        if f is None:
            return jsonify({"success": False, "error": "Missing file field 'predictor'"}), 400

        predictor_library.ensure_dir(PREDICTOR_LIBRARY_DIR)
        predictor_library.ensure_dir(PREDICTOR_LIBRARY_FILES)

        file_bytes = f.read() or b""
        with PREDICTOR_INDEX_LOCK:
            meta = predictor_library.add_predictor(
                index_path=PREDICTOR_LIBRARY_INDEX,
                files_dir=PREDICTOR_LIBRARY_FILES,
                original_filename=f.filename,
                file_bytes=file_bytes,
                max_bytes=PREDICTOR_MAX_BYTES,
                validate_with_dlib=not app.config.get("TESTING", False),
            )

        return (
            jsonify(
                {
                    "success": True,
                    "predictor": {
                        "id": meta.id,
                        "display_name": meta.display_name,
                        "stored_filename": meta.stored_filename,
                        "uploaded_at": meta.uploaded_at,
                        "size_bytes": meta.size_bytes,
                        "num_parts": meta.num_parts,
                    },
                }
            ),
            200,
        )
    except ValueError as e:
        return jsonify({"success": False, "error": str(e)}), 422
    except Exception as e:
        logger.error(f"Error uploading predictor: {e}", exc_info=True)
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/predictors/<predictor_id>", methods=["DELETE"])
@app.route("/api/predictors/<predictor_id>", methods=["DELETE"])
@cross_origin()
@track_metrics
def delete_predictor(predictor_id):
    try:
        predictor_library.ensure_dir(PREDICTOR_LIBRARY_DIR)
        predictor_library.ensure_dir(PREDICTOR_LIBRARY_FILES)
        with PREDICTOR_INDEX_LOCK:
            ok = predictor_library.delete_predictor(
                index_path=PREDICTOR_LIBRARY_INDEX,
                files_dir=PREDICTOR_LIBRARY_FILES,
                predictor_id=predictor_id,
            )
        if not ok:
            return jsonify({"success": False, "error": "Predictor not found"}), 404
        return jsonify({"success": True}), 200
    except Exception as e:
        logger.error(f"Error deleting predictor: {e}", exc_info=True)
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/train_predictor", methods=["POST"])
@cross_origin()
@track_metrics
def start_train_predictor():
    try:
        # Prune completed or failed jobs older than 3600 seconds (1 hour)
        prune_old_jobs(max_age_seconds=3600)

        model_name = request.form.get("model_name", "Custom Predictor").strip()
        f = request.files.get("dataset")
        
        if not f:
            return jsonify({"success": False, "error": "Missing dataset ZIP file"}), 400
            
        # Check upload size using header if available
        if request.content_length and request.content_length > PREDICTOR_MAX_BYTES:
            return jsonify({"success": False, "error": f"Upload size exceeds limit of {PREDICTOR_MAX_BYTES // (1024 * 1024)}MB"}), 413
            
        job_id = str(uuid.uuid4())
        
        # Ensure directories exist
        predictor_library.ensure_dir(PREDICTOR_LIBRARY_DIR)
        predictor_library.ensure_dir(PREDICTOR_LIBRARY_FILES)
        
        # Save ZIP upload to a temporary location
        temp_zip_path = os.path.join(PREDICTOR_LIBRARY_DIR, f"upload_{job_id}.zip")
        f.save(temp_zip_path)
        
        # Enforce actual file size check on disk
        if os.path.getsize(temp_zip_path) > PREDICTOR_MAX_BYTES:
            try:
                os.remove(temp_zip_path)
            except Exception:
                pass
            return jsonify({"success": False, "error": f"Uploaded dataset ZIP file exceeds size limit of {PREDICTOR_MAX_BYTES // (1024 * 1024)}MB"}), 413
            
        # Read optional custom options
        custom_options = {}
        try:
            if "nu" in request.form:
                custom_options["nu"] = max(0.0001, min(1.0, float(request.form["nu"])))
            if "tree_depth" in request.form:
                custom_options["tree_depth"] = max(2, min(8, int(request.form["tree_depth"])))
            if "cascade_depth" in request.form:
                custom_options["cascade_depth"] = max(1, min(60, int(request.form["cascade_depth"])))
            if "oversampling_amount" in request.form:
                custom_options["oversampling_amount"] = max(0, min(50, int(request.form["oversampling_amount"])))
            if "feature_pool_size" in request.form:
                custom_options["feature_pool_size"] = max(50, min(2000, int(request.form["feature_pool_size"])))
            if "num_test_splits" in request.form:
                custom_options["num_test_splits"] = max(5, min(100, int(request.form["num_test_splits"])))
            if "test_split" in request.form:
                custom_options["test_split"] = max(0.0, min(0.5, float(request.form["test_split"])))
        except ValueError as e:
            return jsonify({"success": False, "error": f"Invalid parameter format: {e}"}), 400

        # Initialize registry entry
        save_job_status(job_id, {
            "status": "pending",
            "error": None,
            "predictor": None,
            "created_at": time.time()
        })
            
        def worker_thread(jid, zip_p, name, opts):
            # Enforce global training concurrency (max 1 training job at a time)
            with TRAINING_SEMAPHORE:
                try:
                    # Update status to training
                    status = load_job_status(jid)
                    if status:
                        status["status"] = "training"
                        save_job_status(jid, status)
                        
                    meta = utils.train_predictor_from_zip(
                        model_name=name,
                        zip_path=zip_p,
                        predictor_id=jid,
                        index_path=PREDICTOR_LIBRARY_INDEX,
                        files_dir=PREDICTOR_LIBRARY_FILES,
                        custom_options=opts,
                        index_lock=PREDICTOR_INDEX_LOCK
                    )
                    
                    status = load_job_status(jid)
                    if status:
                        status["status"] = "completed"
                        status["predictor"] = meta
                        save_job_status(jid, status)
                except Exception as ex:
                    logger.error(f"Training worker failed for job {jid}: {ex}", exc_info=True)
                    status = load_job_status(jid)
                    if status:
                        status["status"] = "failed"
                        status["error"] = str(ex)
                        save_job_status(jid, status)
                finally:
                    try:
                        if os.path.exists(zip_p):
                            os.remove(zip_p)
                    except Exception:
                        pass

        # Launch background thread
        t = threading.Thread(target=worker_thread, args=(job_id, temp_zip_path, model_name, custom_options), daemon=True)
        t.start()
        
        return jsonify({
            "success": True,
            "job_id": job_id,
            "message": "Training job started"
        }), 202
        
    except Exception as e:
        logger.error(f"Error starting training job: {e}", exc_info=True)
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/train_status/<job_id>", methods=["GET"])
@cross_origin()
@track_metrics
def get_train_status(job_id):
    job = load_job_status(job_id)
    if not job:
        return jsonify({"success": False, "error": "Job not found"}), 404
        
    return jsonify({
        "success": True,
        "status": job["status"],
        "error": job["error"],
        "predictor": job["predictor"]
    }), 200


@app.route("/free_autoplace", methods=["POST"])
@app.route("/api/free_autoplace", methods=["POST"])
@cross_origin()
@track_metrics
def free_autoplace():
    """
    Free mode explicit auto-landmarking using a globally stored .dat predictor.

    This overwrites any existing XML for the given filename in the current session.
    """
    try:
        filename = request.args.get("filename")
        if not filename:
            return jsonify({"error": "filename parameter is required"}), 400

        body = request.get_json(silent=True) or {}
        predictor_id = body.get("predictor_id") or request.args.get("predictor_id")
        if not predictor_id:
            return jsonify({"error": "predictor_id is required"}), 400

        # Get session-specific folders
        session_id = get_session_id()
        session_data = get_session_folders(session_id)

        safe_name = safe_client_filename(filename)
        image_path = os.path.join(session_data["upload_folder"], safe_name)
        if not os.path.exists(image_path):
            return jsonify({"error": f"File {safe_name} not found in session uploads folder"}), 404

        with PREDICTOR_INDEX_LOCK:
            meta = predictor_library.get_predictor(PREDICTOR_LIBRARY_INDEX, predictor_id)
        if meta is None:
            return jsonify({"error": "Predictor not found"}), 404

        predictor_path = predictor_library.resolve_predictor_path(PREDICTOR_LIBRARY_FILES, meta)
        if not os.path.exists(predictor_path):
            return jsonify({"error": "Predictor file missing on server"}), 404

        xml_path = os.path.join(session_data["outputs_folder"], f"output_{safe_name}.xml")

        # Always overwrite XML
        utils.predictions_to_xml_single(predictor_path, image_path, xml_path)
        utils.dlib_xml_to_pandas(xml_path)
        utils.dlib_xml_to_tps(xml_path)

        data = visual_individual_performance.parse_xml_for_frontend(xml_path)
        data["name"] = safe_name
        data["session_id"] = session_id
        data["view_type"] = "free"
        return jsonify(data), 200
    except Exception as e:
        logger.error(f"Error in free_autoplace: {e}", exc_info=True)
        return jsonify({"error": str(e)}), 500


def cleanup_on_startup():
    """
    Optional cleanup function that can be called on app startup
    to clear any leftover files from previous sessions.
    """
    try:
        logger.info("Performing startup cleanup...")
        directories_to_check = [
            UPLOAD_FOLDER,
            COLOR_CONTRAST_FOLDER,
            INVERT_IMAGE_FOLDER,
            TPS_DOWNLOAD_FOLDER,
            IMAGE_DOWNLOAD_FOLDER,
        ]

        for directory in directories_to_check:
            if os.path.exists(directory):
                file_count = len(
                    [
                        f
                        for f in os.listdir(directory)
                        if os.path.isfile(os.path.join(directory, f))
                    ]
                )
                if file_count > 0:
                    logger.info(f"Found {file_count} files in {directory}")

        logger.info("Startup cleanup completed")
    except Exception as e:
        logger.error(f"Error during startup cleanup: {str(e)}")


# Uncomment the next line if you want to clear files on every app startup
# cleanup_on_startup()


@app.route("/session/start", methods=["POST"])
@app.route("/api/session/start", methods=["POST"])
@cross_origin()
@track_metrics
def start_session():
    """Start a new session and return the session ID."""
    try:
        # SessionService.startNewSession deliberately omits X-Session-ID, but
        # the browser may still send Flask's cookie. That is a new-analysis
        # request, not permission to reuse the cookie's old production pin.
        requested_id = request.headers.get("X-Session-ID")
        if requested_id:
            try:
                requested_id = str(uuid.UUID(requested_id))
            except (ValueError, TypeError, AttributeError):
                return jsonify({"success": False, "error": "Invalid session identifier"}), 400
        session_id = session_manager.create_session(requested_id or None)
        session["session_id"] = session_id

        logger.info(f"Started new session: {session_id}")

        return (
            jsonify(
                {
                    "success": True,
                    "session_id": session_id,
                    "message": "New session started successfully",
                }
            ),
            200,
        )

    except Exception as e:
        logger.error(f"Error starting session: {str(e)}", exc_info=True)
        return (
            jsonify({"success": False, "error": f"Failed to start session: {str(e)}"}),
            500,
        )


@app.route("/session/info", methods=["GET"])
@app.route("/api/session/info", methods=["GET"])
@cross_origin()
@track_metrics
def get_session_info():
    """Get information about the current session."""
    try:
        session_id = get_session_id()
        session_data = session_manager.get_session(session_id)

        if not session_data:
            return jsonify({"success": False, "error": "Session not found"}), 404

        # Count files in session
        file_count = 0
        session_folder = session_data["session_folder"]
        if os.path.exists(session_folder):
            for root, dirs, files in os.walk(session_folder):
                file_count += len(files)

        return (
            jsonify(
                {
                    "success": True,
                    "session_id": session_id,
                    "session_id_short": session_id[:8],
                    "created_at": session_data["created_at"],
                    "session_folder": session_data["session_folder"],
                    "file_count": file_count,
                }
            ),
            200,
        )

    except Exception as e:
        logger.error(f"Error getting session info: {str(e)}", exc_info=True)
        return (
            jsonify(
                {"success": False, "error": f"Failed to get session info: {str(e)}"}
            ),
            500,
        )


@app.route("/session/list", methods=["GET"])
@app.route("/api/session/list", methods=["GET"])
@cross_origin()
@track_metrics
def list_sessions():
    """List all available sessions."""
    try:
        sessions = session_manager.list_sessions()

        return jsonify({"success": True, "sessions": sessions}), 200

    except Exception as e:
        logger.error(f"Error listing sessions: {str(e)}", exc_info=True)
        return (
            jsonify({"success": False, "error": f"Failed to list sessions: {str(e)}"}),
            500,
        )


@app.route("/data", methods=["POST", "OPTIONS"])
@app.route("/api/data", methods=["POST", "OPTIONS"])
@track_metrics
def upload():
    if request.method == "OPTIONS":
        return "", 204

    try:
        # Get session-specific folders
        session_id = get_session_id()
        session_data = get_session_folders(session_id)

        # Get view type from form data
        view_type = request.form.get("view_type", "dorsal")
        # Get toepad predictor type if specified (toe, scale, finger)
        toepad_predictor_type = request.form.get("toepad_predictor_type", "toe")
        predictor_file_path, detector_file_path, yolo_model_path = get_view_type_config(view_type)
        
        # For toepad view type, select the appropriate predictor
        if view_type.lower() == "toepad":
            if toepad_predictor_type == "scale":
                predictor_file_path = TOEPAD_SCALE_PREDICTOR
            elif toepad_predictor_type == "finger":
                predictor_file_path = TOEPAD_FINGER_PREDICTOR
            else:  # default to toe
                predictor_file_path = TOEPAD_TOE_PREDICTOR
        
        skip_prediction = request.form.get("skip_prediction", "false").lower() == "true"

        # Check for generic pipeline model_id (custom trained models)
        model_id = select_model(view_type, request.form.get("model_id"),
                                session_data["session_folder"], predictor_type=toepad_predictor_type)
        generic_manifest = None
        generic_bundle_dir = None
        if model_id:
            generic_manifest, generic_bundle_dir = resolve_inference_model(model_id)
            if not generic_manifest:
                return jsonify({"error": f"Model '{model_id}' not found"}), 404
            logger.info(f"Using generic pipeline engine with model_id={model_id}")

        logger.info(f"Processing images with view type: {view_type}, predictor: {predictor_file_path}, detector: {detector_file_path}, YOLO: {yolo_model_path}, skip_prediction: {skip_prediction}, model_id: {model_id}")

        client_annotations_raw = request.form.get("client_annotations")
        client_annotations_dict = {}
        if client_annotations_raw:
            try:
                ann_list = json.loads(client_annotations_raw)
                for ann in ann_list:
                    client_annotations_dict[ann.get("name")] = ann
            except Exception as e:
                logger.error(f"Failed to parse client_annotations: {e}")

        images = request.files.getlist("image")
        all_data = []

        for image in images:
            if image:
                upload_name = safe_client_filename(image.filename)
                unique_name = f"{os.path.splitext(upload_name)[0]}.jpg"

                # Use session-specific folders
                image_path = os.path.join(session_data["upload_folder"], unique_name)
                processed_path = os.path.join(
                    session_data["processed_folder"], f"processed_{unique_name}"
                )
                inverted_path = os.path.join(
                    session_data["inverted_folder"], f"inverted_{unique_name}"
                )

                # All views share the same uploads folder. Only replace a file if
                # both uploads are known to belong to non-Toepad views.
                is_toepad = view_type.lower() in ("toepad", "toepads")
                try:
                    target = open(image_path, "xb")
                except FileExistsError:
                    views = session_manager.get_metadata(session_id).get("image_views", {})
                    previous = views.get(unique_name)
                    if is_toepad or not previous or previous.lower() in ("toepad", "toepads"):
                        return jsonify({"error": f"{unique_name} already exists. Rename the scan before uploading."}), 409
                    target = open(image_path, "wb")

                # Process images with memory cleanup
                reserved_scan = None
                try:
                    with target:
                        if is_toepad:
                            reserved_scan = os.fstat(target.fileno())
                        image.save(target)
                    session_manager.update_image_view_type(session_id, unique_name, view_type)
                    xray_preprocessing.process_single_image(image_path, processed_path)
                    visual_individual_performance.invert_single_image(
                        image_path, inverted_path
                    )

                    # Free mode: skip ML prediction, return empty coords
                    if skip_prediction:
                        # Create minimal XML for export compatibility
                        xml_output_path = os.path.join(
                            session_data["outputs_folder"], f"output_{unique_name}.xml"
                        )
                        _create_minimal_xml(image_path, xml_output_path)

                        all_data.append({
                            "name": unique_name,
                            "coords": [],
                            "bounding_boxes": [],
                            "session_id": session_id,
                            "view_type": view_type,
                        })
                        logger.info(f"Free mode: skipped prediction for {unique_name}")
                        continue

                    # Generic pipeline engine path: use custom trained model for prediction
                    if generic_manifest:
                        _img = cv2.imread(image_path)
                        if _img is not None:
                            predictions = generic_pipeline_engine.predict(
                                _img, generic_manifest, bundle_dir=generic_bundle_dir
                            )
                            coords, bounding_boxes = generic_predictions_to_annotations(predictions)

                            provenance = record_model_provenance(session_data, unique_name, generic_manifest, image_path)
                            all_data.append({
                                "model_provenance": provenance,
                                "name": unique_name,
                                "coords": coords,
                                "bounding_boxes": bounding_boxes,
                                "session_id": session_id,
                                "view_type": view_type,
                            })
                            logger.info(f"Generic pipeline prediction for {unique_name}: {len(coords)} landmarks, {len(bounding_boxes)} objects")
                        else:
                            all_data.append({
                                "name": unique_name,
                                "coords": [],
                                "bounding_boxes": [],
                                "session_id": session_id,
                                "view_type": view_type,
                                "error": "Failed to read image",
                            })
                        continue

                    # Generate the prediction XML in the session outputs folder
                    xml_output_path = os.path.join(
                        session_data["outputs_folder"], f"output_{unique_name}.xml"
                    )

                    client_ann = client_annotations_dict.get(image.filename)
                    if client_ann:
                        logger.info(f"Using client-provided ONNX Web annotations for {unique_name}")
                        # TEMP DEBUG: dump client_ann to file
                        try:
                            with open('/tmp/debug_client_ann.json', 'w') as _f:
                                json.dump(client_ann, _f, indent=2)
                            logger.info(f"DEBUG: Wrote client_ann to /tmp/debug_client_ann.json")
                        except Exception as _e:
                            logger.error(f"DEBUG dump failed: {_e}")

                        # Supplement client annotations with backend YOLO for ruler/id
                        # if the frontend model didn't detect them
                        client_ann = _supplement_client_annotations_with_yolo(
                            client_ann, image_path, get_cached_yolo_model()
                        )

                        utils.predictions_to_xml_single_from_client_annotations(
                            image_path,
                            xml_output_path,
                            client_ann,
                            toe_predictor_path=TOEPAD_TOE_PREDICTOR,
                            finger_predictor_path=TOEPAD_FINGER_PREDICTOR,
                            target_predictor_type=toepad_predictor_type,
                            cached_dlib_predictors=get_cached_dlib_predictors()
                        )

                        # Set root and images_e for further processing
                        root = ET.parse(xml_output_path).getroot()
                        images_e = root.findall('.//image')
                        utils.pretty_xml(root, xml_output_path)
                    elif view_type.lower() == "toepad" and yolo_model_path and os.path.exists(yolo_model_path):
                        logger.info(f"Using YOLO detection for toepad view: {yolo_model_path}")
                        utils.predictions_to_xml_single_with_yolo(
                            image_path,
                            xml_output_path,
                            yolo_model_path,
                            toe_predictor_path=TOEPAD_TOE_PREDICTOR,
                            scale_predictor_path=TOEPAD_SCALE_PREDICTOR,
                            finger_predictor_path=TOEPAD_FINGER_PREDICTOR,
                            cached_yolo_model=get_cached_yolo_model(),
                            cached_dlib_predictors=get_cached_dlib_predictors()
                        )
                        logger.info(f"YOLO processing completed for {unique_name}")
                    elif view_type.lower() == "dorsal":
                        logger.info(f"Using Hybrid Best-Performance prediction for dorsal view")
                        utils.predictions_to_xml_dorsal_hybrid(
                            image_path,
                            xml_output_path,
                            DORSAL_PREDICTOR_FILE,
                            SCALE_PREDICTOR_FILE,
                            cached_dlib_predictors=get_cached_dlib_predictors()
                        )
                    elif detector_file_path and os.path.exists(detector_file_path):
                        utils.predictions_to_xml_single_with_detector(
                            predictor_file_path, image_path, xml_output_path, detector_file_path
                        )
                    elif predictor_file_path and os.path.exists(predictor_file_path):
                        logger.info(f"Using single predictor for view_type={view_type}: {predictor_file_path}")
                        utils.predictions_to_xml_single(
                            predictor_file_path, image_path, xml_output_path
                        )
                    else:
                        logger.warning(f"No valid predictor model file available for view_type={view_type} (predictor={predictor_file_path}). Creating minimal XML.")
                        _create_minimal_xml(image_path, xml_output_path)

                    # Generate CSV and TPS output files in the session outputs folder
                    csv_output_path = os.path.join(
                        session_data["outputs_folder"], f"output_{unique_name}.csv"
                    )
                    tps_output_path = os.path.join(
                        session_data["outputs_folder"], f"output_{unique_name}.tps"
                    )
                    utils.dlib_xml_to_pandas(xml_output_path)
                    utils.dlib_xml_to_tps(xml_output_path)

                    # Create export directory and store files there
                    export_dir = export_handler.create_export_directory(unique_name)

                    # Copy original files to export directory
                    export_handler.copy_file_to_export(image_path, export_dir)
                    export_handler.copy_file_to_export(
                        processed_path, export_dir, f"processed_{unique_name}"
                    )
                    export_handler.copy_file_to_export(
                        inverted_path, export_dir, f"inverted_{unique_name}"
                    )
                    export_handler.copy_file_to_export(
                        xml_output_path, export_dir, f"{os.path.basename(xml_output_path)}"
                    )
                    export_handler.copy_file_to_export(
                        csv_output_path, export_dir, f"{os.path.basename(csv_output_path)}"
                    )
                    export_handler.copy_file_to_export(
                        tps_output_path, export_dir, f"{os.path.basename(tps_output_path)}"
                    )

                    # Parse XML for frontend
                    data = visual_individual_performance.parse_xml_for_frontend(
                        xml_output_path
                    )
                    
                    data["name"] = unique_name
                    data["session_id"] = session_id
                    data["view_type"] = view_type
                    
                    if client_ann and "bounding_boxes" in client_ann:
                        data["bounding_boxes"] = client_ann["bounding_boxes"]
                        
                    all_data.append(data)

                    logger.info(
                        f"Processed image: {unique_name} for session: {session_id[:8]}"
                    )
                    
                    # Force garbage collection after each image
                    import gc
                    gc.collect()
                    
                except Exception as img_error:
                    logger.error(f"Error processing image {unique_name}: {str(img_error)}", exc_info=True)
                    # Add error info to response so client knows what went wrong
                    all_data.append({
                        "name": unique_name,
                        "error": str(img_error),
                        "coords": [],
                        "bounding_boxes": []
                    })
                    # Continue with next image instead of failing completely
                    continue
                finally:
                    if reserved_scan is not None and all_data and all_data[-1].get("error"):
                        # Permit a retry without deleting a newer scan after Clear History.
                        try:
                            if os.path.samestat(reserved_scan, os.stat(image_path)):
                                os.unlink(image_path)
                        except FileNotFoundError:
                            pass

        return jsonify(all_data)

    except ProductionSelectionError as exc:
        return jsonify({"success": False, "error": str(exc)}), 503

    except Exception as e:
        logger.error(f"Error in upload: {str(e)}", exc_info=True)
        return jsonify({"error": str(e)}), 500


@app.route("/image", methods=["POST"])
@cross_origin()
@track_metrics
def get_input_image():
    image_filename = request.args.get("image_filename")
    if not image_filename:
        return jsonify({"error": "image_filename query parameter is required"}), 400

    try:
        image_filename = safe_client_filename(image_filename)
        # Get session-specific folders
        session_id = get_session_id()
        session_data = get_session_folders(session_id)

        image_data = {}

        # Define exact paths for each image version using session folders
        paths = {
            "image1": os.path.join(
                session_data["processed_folder"], f"processed_{image_filename}"
            ),
            "image2": os.path.join(
                session_data["inverted_folder"], f"inverted_{image_filename}"
            ),
            "image3": os.path.join(session_data["upload_folder"], image_filename),
        }

        for key, path in paths.items():
            if not os.path.exists(path):
                logger.warning(f"Image not found at {path}")
                # Don't fail - continue with other images
                image_data[key] = ""
                continue

            # Read file in chunks to reduce memory usage
            try:
                with open(path, "rb") as f:
                    # Read in chunks to avoid loading entire file into memory at once
                    chunk_size = 8192  # 8KB chunks
                    chunks = []
                    while True:
                        chunk = f.read(chunk_size)
                        if not chunk:
                            break
                        chunks.append(chunk)
                    
                    # Combine chunks and encode
                    file_data = b''.join(chunks)
                    image_data[key] = b64encode(file_data).decode("utf-8")
                    
                    # Clear chunks to free memory
                    del chunks
                    del file_data
                    
            except Exception as read_error:
                logger.error(f"Error reading image {path}: {str(read_error)}")
                image_data[key] = ""

        # Check if we have at least the original image
        if not image_data["image3"]:
            return jsonify({"error": "Original image not found"}), 404

        # Force garbage collection after processing
        import gc
        gc.collect()

        return jsonify(image_data)

    except Exception as e:
        logger.error(f"Error getting image: {str(e)}", exc_info=True)
        return jsonify({"error": str(e)}), 500


@app.route("/image_file", methods=["GET"])
@cross_origin()
@track_metrics
def serve_image_file():
    """Serve the raw image file for the requested version (original, inverted, or color_contrasted)."""
    image_filename = request.args.get("image_filename")
    image_type = request.args.get("type", "original") # original, inverted, color_contrasted
    
    if not image_filename:
        return jsonify({"error": "image_filename query parameter is required"}), 400

    try:
        image_filename = safe_client_filename(image_filename)
        # Use explicit session_id from query params since HTTP GET from <image> tag lacks custom headers
        session_id = request.args.get("session_id")
        if not session_id:
            session_id = get_session_id()
            
        session_data = get_session_folders(session_id)

        # Map type to the correct session folder and filename prefix
        if image_type == "color_contrasted":
            folder = session_data["processed_folder"]
            # The backend prefix usually stored in "image1" locally: processed_
            filename_to_serve = f"processed_{image_filename}"
        elif image_type == "inverted":
            folder = session_data["inverted_folder"] 
            # The backend prefix usually stored in "image2" locally: inverted_
            filename_to_serve = f"inverted_{image_filename}"
        else: # original
            folder = session_data["upload_folder"]
            # "image3", no prefix
            filename_to_serve = image_filename

        file_path = os.path.join(folder, filename_to_serve)
        if not os.path.exists(file_path):
             logger.warning(f"Image not found at {file_path}")
             return jsonify({"error": f"Image {filename_to_serve} not found in {image_type} folder"}), 404

        return send_from_directory(folder, filename_to_serve)

    except Exception as e:
        logger.error(f"Error serving image file: {str(e)}", exc_info=True)
        return jsonify({"error": str(e)}), 500



def session_image_url(session_id, image_path):
    """URL the API advertises for an annotated image belonging to a session."""
    return f"/images/{session_id[:8]}/{quote(os.path.basename(image_path))}"


@app.route("/endpoint", methods=["POST"])
@cross_origin()
@track_metrics
def process_scatter_data():
    data = request.json
    if not data:
        return jsonify({"error": "No data provided"}), 400

    coords = data.get("coords")
    name = data.get("name")
    view_type = data.get("view_type", "dorsal")

    if not coords or not name:
        return jsonify({"error": "Missing required data: coords or name"}), 400

    try:
        name = safe_client_filename(name)
        # Get view type configuration
        predictor_file_path, detector_file_path, yolo_model_path = get_view_type_config(view_type)
        
        # Get session-specific folders
        session_id = get_session_id()
        session_data = get_session_folders(session_id)

        # Remove file extension if present
        base_name = os.path.splitext(name)[0]

        # Create export directory for this output
        export_dir = export_handler.create_export_directory(name)

        # Create TPS file in session TPS folder and export directory
        tps_file_path = os.path.join(session_data["tps_folder"], f"{base_name}.tps")
        export_tps_path = export_handler.export_tps_file(coords, name, export_dir)

        logger.info(f"Creating TPS file at: {tps_file_path}")
        logger.info(f"Creating TPS file in export directory: {export_tps_path}")
        logger.info(f"Number of coordinates: {len(coords)}")
        logger.info(f"First coordinate: {coords[0] if coords else 'No coordinates'}")

        with open(tps_file_path, "w", encoding="utf-8", newline="\n") as tps_file:
            tps_file.write(f"LM={len(coords)}\n")
            # Get image height for y-flip
            from PIL import Image

            image_path = os.path.join(session_data["upload_folder"], name)
            with Image.open(image_path) as img:
                height = img.height

            # Write coordinates
            for point in coords:
                # Ensure points have x and y values
                if "x" in point and "y" in point:
                    x = float(point["x"])
                    y = float(point["y"])
                    # Flip y to make origin bottom-left
                    y_flipped = height - y
                    tps_file.write(f"{x} {y_flipped}\n")
                else:
                    logger.warning(f"Invalid point data: {point}")

            # Write image name without extension
            tps_file.write(f"IMAGE={base_name}")

        # Create annotated image
        try:
            logger.info(f"Creating annotated image for: {tps_file_path}")
            output_paths = visual_individual_performance.create_image(
                tps_file_path,
                session_data["image_download_folder"],
                session_data["upload_folder"],
            )

            # Copy annotated images to export directory
            for path in output_paths:
                export_handler.copy_file_to_export(path, export_dir)

            # Construct URLs for the generated images
            image_urls = []
            if output_paths:
                for path in output_paths:
                    image_urls.append(session_image_url(session_id, path))

            logger.info(f"Annotated images created: {output_paths}")

            return jsonify(
                {
                    "message": "TPS file and annotated image generated successfully",
                    "tps_file": tps_file_path,
                    "export_dir": export_dir,
                    "image_paths": output_paths,
                    "image_urls": image_urls,
                    "session_id": session_id,
                }
            )
        except Exception as e:
            logger.error(f"Error creating annotated image: {str(e)}", exc_info=True)
            return jsonify(
                {
                    "message": "TPS file generated but image creation failed",
                    "tps_file": tps_file_path,
                    "export_dir": export_dir,
                    "error": str(e),
                    "session_id": session_id,
                }
            )
    except Exception as e:
        logger.error(f"Error processing scatter data: {str(e)}", exc_info=True)
        return jsonify({"error": str(e)}), 500


@app.route("/images/<session_id_short>/<path:filename>")
@track_metrics
def serve_session_image(session_id_short, filename):
    """Serve images from session-specific folders."""
    try:
        session_folder = session_manager.find_session_folder(session_id_short)
        if session_folder:
            image_download_folder = os.path.join(session_folder, "annotated")
            if os.path.exists(os.path.join(image_download_folder, filename)):
                return send_from_directory(image_download_folder, filename)

        # Fallback to global folder for backward compatibility
        return send_from_directory(IMAGE_DOWNLOAD_FOLDER, filename)

    except Exception as e:
        logger.error(f"Error serving session image: {str(e)}", exc_info=True)
        return jsonify({"error": "Image not found"}), 404


@app.route("/images/<path:filename>")
@track_metrics
def serve_image(filename):
    """Serve images from the current session or global folder."""
    try:
        # Try to get current session's image folder
        session_id = request.headers.get("X-Session-ID")
        if session_id:
            session_data = session_manager.get_session(session_id)
            if session_data:
                image_download_folder = session_data["image_download_folder"]
                image_path = os.path.join(image_download_folder, filename)
                if os.path.exists(image_path):
                    return send_from_directory(image_download_folder, filename)

        # Fallback to global folder
        return send_from_directory(IMAGE_DOWNLOAD_FOLDER, filename)

    except Exception as e:
        logger.error(f"Error serving image: {str(e)}", exc_info=True)
        return jsonify({"error": "Image not found"}), 404


# New endpoint to list all files in the session upload folder
@app.route("/list_uploads", methods=["GET"])
@app.route("/api/list_uploads", methods=["GET"])
@cross_origin()
@track_metrics
def list_uploads():
    try:
        session_id = get_session_id()
        session_data = get_session_folders(session_id)
        upload_folder = session_data["upload_folder"]

        if not os.path.exists(upload_folder):
            return jsonify([]), 200

        # Get session metadata to associate view types with files
        metadata = session_manager.get_metadata(session_id)
        image_views = metadata.get("image_views", {})

        results = []
        for filename in sorted(os.listdir(upload_folder)):
            if filename.startswith("annotations.") or filename.endswith((".xml", ".tps", ".csv", ".json", ".txt")):
                continue
            file_path = os.path.join(upload_folder, filename)
            if os.path.isfile(file_path):
                _, ext = os.path.splitext(filename)
                if ext.lower() in valid_extensions:
                    view_type = image_views.get(filename, "dorsal")  # Default to dorsal if unknown
                    results.append({"filename": filename, "view_type": view_type})

        logger.info(
            f"Found {len(results)} files in session upload folder for session: {session_id[:8]}"
        )
        return jsonify(results), 200
    except Exception as e:
        logger.error(f"Error listing session upload directory: {str(e)}", exc_info=True)
        return jsonify({"error": str(e)}), 500


# Endpoint to process an existing image from the session uploads folder
@app.route("/process_existing", methods=["POST"])
@app.route("/api/process_existing", methods=["POST"])
@cross_origin()
@track_metrics
def process_existing():
    try:
        filename = request.args.get("filename")
        if not filename:
            return jsonify({"error": "filename parameter is required"}), 400
        filename = safe_client_filename(filename)

        # Get view type from query parameters
        view_type = request.args.get("view_type", "dorsal")
        toepad_predictor_type = request.args.get("toepad_predictor_type", "toe")
        model_id = request.args.get("model_id")
        predictor_file_path, detector_file_path, yolo_model_path = get_view_type_config(view_type)
        
        # For toepad view type, select the appropriate predictor
        if view_type.lower() == "toepad":
            if toepad_predictor_type == "scale":
                predictor_file_path = TOEPAD_SCALE_PREDICTOR
            elif toepad_predictor_type == "finger":
                predictor_file_path = TOEPAD_FINGER_PREDICTOR
            else:  # default to toe
                predictor_file_path = TOEPAD_TOE_PREDICTOR
        
        # Get session-specific folders
        session_id = get_session_id()
        session_data = get_session_folders(session_id)
        model_id = select_model(view_type, model_id, session_data["session_folder"],
                                predictor_type=toepad_predictor_type, filename=filename)

        image_path = os.path.join(session_data["upload_folder"], filename)
        
        if not os.path.exists(image_path):
            return (
                jsonify(
                    {"error": f"File {filename} not found in session uploads folder"}
                ),
                404,
            )

        # Reprocessing a file must not change which view owns the original.
        session_manager.update_image_view_type(session_id, filename, view_type, only_if_missing=True)

        # Create export directory for this processing
        export_dir = export_handler.create_export_directory(filename)

        # Check if the processed versions already exist in session folders
        processed_path = os.path.join(
            session_data["processed_folder"], f"processed_{filename}"
        )
        inverted_path = os.path.join(
            session_data["inverted_folder"], f"inverted_{filename}"
        )
        xml_path = os.path.join(
            session_data["outputs_folder"], f"output_{filename}.xml"
        )

        # Process the image if needed
        if not os.path.exists(processed_path):
            xray_preprocessing.process_single_image(image_path, processed_path)

        if not os.path.exists(inverted_path):
            visual_individual_performance.invert_single_image(image_path, inverted_path)

        if model_id:
            manifest, bundle_dir = resolve_inference_model(model_id)
            if not manifest:
                return jsonify({"error": f"Model '{model_id}' not found"}), 404
            image_data = cv2.imread(image_path)
            if image_data is None:
                return jsonify({"error": f"Failed to read image {filename}"}), 400
            predictions = generic_pipeline_engine.predict(
                image_data, manifest, bundle_dir=bundle_dir
            )
            coords, bounding_boxes = generic_predictions_to_annotations(predictions)
            provenance = record_model_provenance(session_data, filename, manifest, image_path)
            return jsonify(
                {
                    "name": filename,
                    "coords": coords,
                    "model_provenance": provenance,
                    "bounding_boxes": bounding_boxes,
                    "session_id": session_id,
                    "view_type": view_type,
                }
            )

        # Generate XML if it doesn't exist
        if not os.path.exists(xml_path):
            if view_type.lower() == "free":
                _create_minimal_xml(image_path, xml_path)
            # Use YOLO-based prediction for toepad, detector-based for others, or original function
            elif view_type.lower() == "toepad" and yolo_model_path and os.path.exists(yolo_model_path):
                utils.predictions_to_xml_single_with_yolo(
                    image_path, 
                    xml_path, 
                    yolo_model_path,
                    toe_predictor_path=TOEPAD_TOE_PREDICTOR,
                    scale_predictor_path=TOEPAD_SCALE_PREDICTOR,
                    finger_predictor_path=TOEPAD_FINGER_PREDICTOR,
                    target_predictor_type=toepad_predictor_type,
                    cached_yolo_model=get_cached_yolo_model(),
                    cached_dlib_predictors=get_cached_dlib_predictors()
                )
            elif view_type.lower() == "dorsal" and DORSAL_PREDICTOR_FILE and os.path.exists(DORSAL_PREDICTOR_FILE):
                logger.info(f"Using Hybrid Best-Performance prediction for dorsal view (existing image)")
                utils.predictions_to_xml_dorsal_hybrid(
                    image_path,
                    xml_path,
                    DORSAL_PREDICTOR_FILE,
                    SCALE_PREDICTOR_FILE,
                    cached_dlib_predictors=get_cached_dlib_predictors()
                )
            elif detector_file_path and os.path.exists(detector_file_path):
                utils.predictions_to_xml_single_with_detector(
                    predictor_file_path, image_path, xml_path, detector_file_path
                )
            elif predictor_file_path and os.path.exists(predictor_file_path):
                utils.predictions_to_xml_single(
                    predictor_file_path, image_path, xml_path
                )
            else:
                logger.warning(f"No valid predictor model file available for view_type={view_type} (predictor={predictor_file_path}). Creating minimal XML.")
                _create_minimal_xml(image_path, xml_path)

            utils.dlib_xml_to_pandas(xml_path)
            utils.dlib_xml_to_tps(xml_path)

        csv_path = os.path.join(
            session_data["outputs_folder"], f"output_{filename}.csv"
        )
        tps_path = os.path.join(
            session_data["outputs_folder"], f"output_{filename}.tps"
        )
        if not os.path.exists(csv_path) and os.path.exists(xml_path):
            try:
                utils.dlib_xml_to_pandas(xml_path)
            except Exception as _e:
                logger.warning(f"Failed to generate csv from xml: {_e}")
        if not os.path.exists(tps_path) and os.path.exists(xml_path):
            try:
                utils.dlib_xml_to_tps(xml_path)
            except Exception as _e:
                logger.warning(f"Failed to generate tps from xml: {_e}")

        # Copy all files to export directory
        export_handler.copy_file_to_export(image_path, export_dir)
        export_handler.copy_file_to_export(
            processed_path, export_dir, f"processed_{filename}"
        )
        export_handler.copy_file_to_export(
            inverted_path, export_dir, f"inverted_{filename}"
        )
        export_handler.copy_file_to_export(
            xml_path, export_dir, os.path.basename(xml_path)
        )

        # Copy CSV and TPS files
        csv_path = os.path.join(
            session_data["outputs_folder"], f"output_{filename}.csv"
        )
        tps_path = os.path.join(
            session_data["outputs_folder"], f"output_{filename}.tps"
        )
        if os.path.exists(csv_path):
            export_handler.copy_file_to_export(
                csv_path, export_dir, os.path.basename(csv_path)
            )
        if os.path.exists(tps_path):
            export_handler.copy_file_to_export(
                tps_path, export_dir, os.path.basename(tps_path)
            )

        # Parse XML for frontend
        data = visual_individual_performance.parse_xml_for_frontend(xml_path)
        
        data["name"] = filename
        data["export_dir"] = export_dir
        data["session_id"] = session_id
        data["view_type"] = view_type

        logger.info(
            f"Processed existing image: {filename} for session: {session_id[:8]} with view type: {view_type}"
        )
        return jsonify(data)

    except ProductionSelectionError as exc:
        return jsonify({"success": False, "error": str(exc)}), 503

    except Exception as e:
        logger.error(f"Error processing existing image: {str(e)}", exc_info=True)
        return jsonify({"error": str(e)}), 500


# New endpoint to save annotations (updated landmark points)
@app.route("/save_annotations", methods=["POST"])
@app.route("/api/save_annotations", methods=["POST"])
@cross_origin()
@track_metrics
def save_annotations():
    try:
        data = request.json
        if not data:
            return jsonify({"error": "No data provided"}), 400

        coords = data.get("coords")
        name = data.get("name")
        view_type = data.get("view_type", "dorsal")

        if not coords or not name:
            return jsonify({"error": "Missing required data: coords or name"}), 400
        name = safe_client_filename(name)

        # Get view type configuration
        predictor_file_path, detector_file_path, yolo_model_path = get_view_type_config(view_type)
        
        # For toepad view type, select the appropriate predictor (default to toe)
        if view_type.lower() == "toepad":
            toepad_predictor_type = data.get("toepad_predictor_type", "toe")
            if toepad_predictor_type == "scale":
                predictor_file_path = TOEPAD_SCALE_PREDICTOR
            elif toepad_predictor_type == "finger":
                predictor_file_path = TOEPAD_FINGER_PREDICTOR
            else:
                predictor_file_path = TOEPAD_TOE_PREDICTOR

        # Get session-specific folders
        session_id = get_session_id()
        session_data = get_session_folders(session_id)

        # Remove file extension if present for base name
        base_name = os.path.splitext(name)[0]

        # Create timestamp for version control
        timestamp = int(time.time())

        # Define filenames for the output files in session folders
        xml_path = os.path.join(session_data["outputs_folder"], f"output_{name}.xml")
        csv_path = os.path.join(session_data["outputs_folder"], f"output_{name}.csv")
        tps_path = os.path.join(session_data["outputs_folder"], f"output_{name}.tps")

        # Create backup of existing files if they exist
        if os.path.exists(xml_path):
            shutil.copy2(xml_path, f"{xml_path}.{timestamp}.bak")
        if os.path.exists(csv_path):
            shutil.copy2(csv_path, f"{csv_path}.{timestamp}.bak")
        if os.path.exists(tps_path):
            shutil.copy2(tps_path, f"{tps_path}.{timestamp}.bak")

        # Create export directory for this save operation
        export_dir = export_handler.create_export_directory(
            f"{name}_updated_{timestamp}"
        )

        # Update XML file with new coordinates
        # Since we need direct XML manipulation, we'll read the current XML
        if os.path.exists(xml_path):
            try:
                import xml.etree.ElementTree as ET

                tree = ET.parse(xml_path)
                root = tree.getroot()

                # Find the image element for our file
                for image in root.findall(".//image"):
                    if name in image.get("file", ""):
                        # Found the right image, now update the coordinates
                        boxes = image.findall(".//box")
                        for box in boxes:
                            # Remove existing parts
                            for part in box.findall("part"):
                                box.remove(part)

                        # Add new parts based on the provided coordinates
                        for i, point in enumerate(coords):
                            if "x" not in point or "y" not in point:
                                continue
                            
                            x_coord = float(point["x"])
                            y_coord = float(point["y"])
                            
                            target_box = None
                            box_idx = point.get("box_idx")
                            
                            if box_idx is not None and isinstance(box_idx, int) and 0 <= box_idx < len(boxes):
                                target_box = boxes[box_idx]
                            elif len(boxes) > 0:
                                # Fallback: Find the closest bounding box representing the clicked region
                                best_dist = float('inf')
                                for b in boxes:
                                    top = float(b.get("top", 0))
                                    left = float(b.get("left", 0))
                                    width = float(b.get("width", 0))
                                    height = float(b.get("height", 0))
                                    cx = left + width / 2.0
                                    cy = top + height / 2.0
                                    dist = (x_coord - cx)**2 + (y_coord - cy)**2
                                    if dist < best_dist:
                                        best_dist = dist
                                        target_box = b
                            
                            if target_box is not None:
                                part = ET.SubElement(target_box, "part")
                                # Try to use the original landmark ID, fallback to sequential order
                                landmark_id = point.get("landmark_id", len(target_box.findall("part")))
                                part.set("name", str(landmark_id))
                                part.set("x", str(int(x_coord)))
                                part.set("y", str(int(y_coord)))

                # Save the updated XML
                utils.pretty_xml(root, xml_path)

                # Now regenerate CSV and TPS files
                utils.dlib_xml_to_pandas(xml_path)
                utils.dlib_xml_to_tps(xml_path)

                logger.info(f"Updated XML, CSV, and TPS files for {name}")
            except Exception as xml_e:
                logger.error(f"Error updating XML file: {str(xml_e)}", exc_info=True)
                # If XML update fails, create TPS file directly
                logger.info("Falling back to direct TPS file creation")

        # Create TPS file directly from coordinates
        tps_file_path = os.path.join(session_data["tps_folder"], f"{base_name}.tps")
        export_tps_path = export_handler.export_tps_file(coords, name, export_dir)

        logger.info(f"Created TPS file at: {tps_file_path}")
        logger.info(f"Created TPS file in export directory: {export_tps_path}")

        # Generate annotated image with updated points
        try:
            output_paths = visual_individual_performance.create_image(
                tps_file_path,
                session_data["image_download_folder"],
                session_data["upload_folder"],
            )

            # Copy all generated files to the export directory
            if os.path.exists(xml_path):
                export_handler.copy_file_to_export(
                    xml_path, export_dir, os.path.basename(xml_path)
                )
            if os.path.exists(csv_path):
                export_handler.copy_file_to_export(
                    csv_path, export_dir, os.path.basename(csv_path)
                )

            # Copy the annotated images
            for path in output_paths:
                export_handler.copy_file_to_export(path, export_dir)

            logger.info(
                f"Annotations saved successfully for {name} in session {session_id[:8]}"
            )

            return jsonify(
                {
                    "message": "Annotations saved successfully",
                    "export_dir": export_dir,
                    "session_id": session_id,
                    "files": {
                        "xml": xml_path if os.path.exists(xml_path) else None,
                        "csv": csv_path if os.path.exists(csv_path) else None,
                        "tps": tps_path if os.path.exists(tps_path) else None,
                        "images": output_paths,
                    },
                }
            )

        except Exception as img_e:
            logger.error(f"Error creating annotated image: {str(img_e)}", exc_info=True)
            return jsonify(
                {
                    "message": "Annotations saved but image creation failed",
                    "export_dir": export_dir,
                    "session_id": session_id,
                    "error": str(img_e),
                }
            )

    except Exception as e:
        logger.error(f"Error saving annotations: {str(e)}", exc_info=True)
        return jsonify({"error": str(e)}), 500


# New endpoint to create zip from all export directories
@app.route("/download_all", methods=["GET"])
@app.route("/api/download_all", methods=["GET"])
@cross_origin()
@track_metrics
def download_all_exports():
    try:
        # Get all export directories
        export_dirs = export_handler.collect_all_export_directories()

        if not export_dirs:
            return jsonify({"error": "No exports found to download"}), 404

        # Create a zip file containing all export directories
        zip_path = export_handler.create_export_zip(export_dirs)

        if not zip_path:
            return jsonify({"error": "Failed to create zip file"}), 500

        # Return the file for download
        return send_file(
            zip_path,
            as_attachment=True,
            download_name=os.path.basename(zip_path),
            mimetype="application/zip",
        )

    except Exception as e:
        logger.error(f"Error creating zip file: {str(e)}", exc_info=True)
        return jsonify({"error": str(e)}), 500


@app.route("/system/status", methods=["GET"])
@cross_origin()
@track_metrics
@localhost_only
def system_status():
    """Get current system status including CPU, memory, and disk usage"""
    try:
        system_info = get_system_info()
        return jsonify({
            "success": True,
            "timestamp": time.time(),
            "system": system_info
        }), 200
    except Exception as e:
        logger.error(f"Error getting system status: {str(e)}", exc_info=True)
        return jsonify({
            "success": False,
            "error": f"Failed to get system status: {str(e)}"
        }), 500

@app.route("/system/cpu", methods=["GET"])
@cross_origin()
@track_metrics
@localhost_only
def cpu_usage():
    """Get current CPU usage"""
    try:
        cpu_percent = get_cpu_usage()
        return jsonify({
            "success": True,
            "cpu_percent": cpu_percent,
            "timestamp": time.time()
        }), 200
    except Exception as e:
        logger.error(f"Error getting CPU usage: {str(e)}", exc_info=True)
        return jsonify({
            "success": False,
            "error": f"Failed to get CPU usage: {str(e)}"
        }), 500

@app.route("/system/memory", methods=["GET"])
@cross_origin()
@track_metrics
@localhost_only
def memory_usage():
    """Get current memory usage"""
    try:
        memory_percent = get_memory_usage()
        memory = psutil.virtual_memory()
        return jsonify({
            "success": True,
            "memory_percent": memory_percent,
            "memory_available_gb": round(memory.available / (1024**3), 2),
            "memory_total_gb": round(memory.total / (1024**3), 2),
            "memory_used_gb": round(memory.used / (1024**3), 2),
            "timestamp": time.time()
        }), 200
    except Exception as e:
        logger.error(f"Error getting memory usage: {str(e)}", exc_info=True)
        return jsonify({
            "success": False,
            "error": f"Failed to get memory usage: {str(e)}"
        }), 500

@app.route("/system/memory/cleanup", methods=["POST"])
@cross_origin()
@track_metrics
@localhost_only
def memory_cleanup():
    """Force memory cleanup"""
    try:
        freed_mb = cleanup_memory()
        memory = psutil.virtual_memory()
        return jsonify({
            "success": True,
            "freed_mb": freed_mb,
            "memory_percent": memory.percent,
            "memory_available_gb": round(memory.available / (1024**3), 2),
            "memory_used_gb": round(memory.used / (1024**3), 2),
            "timestamp": time.time()
        }), 200
    except Exception as e:
        logger.error(f"Error during memory cleanup: {str(e)}", exc_info=True)
        return jsonify({
            "success": False,
            "error": f"Failed to cleanup memory: {str(e)}"
        }), 500

@app.route("/clear_history", methods=["POST"])
@app.route("/api/clear_history", methods=["POST"])
@cross_origin()
@track_metrics
def clear_history():
    """
    Clear all files and history data for the current session.
    This includes uploaded images, processed files, outputs, and export directories for this session only.
    """
    try:
        session_id = get_session_id()

        # Use session manager to clear session-specific files
        result = session_manager.clear_session(session_id)

        if result["success"]:
            logger.info(f"Session history cleared for session: {session_id[:8]}")
            
            # Force memory cleanup after clearing history
            freed_mb = cleanup_memory()
            logger.info(f"Memory cleanup after history clear freed {freed_mb:.2f} MB")
            
            # Add memory cleanup info to response
            result["memory_cleanup"] = {
                "freed_mb": freed_mb,
                "memory_percent": get_memory_usage()
            }
            
            return jsonify(result), 200
        else:
            logger.error(
                f"Failed to clear session history: {result.get('error', 'Unknown error')}"
            )
            return jsonify(result), 500

    except Exception as e:
        logger.error(f"Error clearing session history: {str(e)}", exc_info=True)
        return (
            jsonify(
                {
                    "success": False,
                    "error": f"Failed to clear session history: {str(e)}",
                }
            ),
            500,
        )


def verify_webhook_signature(payload, signature):
    """Verify GitHub webhook signature"""
    if not signature or not WEBHOOK_SECRET or WEBHOOK_SECRET == "your-webhook-secret-here":
        return False
    
    expected_signature = 'sha256=' + hmac.new(
        WEBHOOK_SECRET.encode('utf-8'),
        payload,
        hashlib.sha256
    ).hexdigest()
    
    return hmac.compare_digest(signature, expected_signature)


DEPLOY_SCRIPT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "deploy.sh")
DEPLOY_LOG_PATH = "/var/log/automorph/deploy.log" if os.path.exists("/var/log/automorph") else "/var/log/lizardmorph/deploy.log"


@app.route("/webhook", methods=["POST"])
@cross_origin()
@track_metrics
def github_webhook():
    """GitHub webhook endpoint for auto-deployment.

    Receives push events from GitHub, verifies the signature, and launches
    deploy.sh in a fully detached process (new session) so it survives
    the backend restart that happens at the end of the deploy.
    """
    try:
        payload = request.get_data()

        if VERIFY_SIGNATURE:
            signature = request.headers.get('X-Hub-Signature-256', '')
            if not verify_webhook_signature(payload, signature):
                logger.warning("Invalid webhook signature")
                return jsonify({"error": "Invalid signature"}), 401

        data = request.get_json()

        if (data.get('ref') == f'refs/heads/{MAIN_BRANCH}' and
                data.get('repository', {}).get('name') == REPO_NAME):

            logger.info(f"Push to {MAIN_BRANCH} detected — launching deploy.sh")

            if not os.path.isfile(DEPLOY_SCRIPT):
                logger.error(f"Deploy script not found: {DEPLOY_SCRIPT}")
                return jsonify({"error": "Deploy script missing"}), 500

            os.makedirs(os.path.dirname(DEPLOY_LOG_PATH), exist_ok=True)
            log_fd = open(DEPLOY_LOG_PATH, "a")
            subprocess.Popen(
                [DEPLOY_SCRIPT],
                stdout=log_fd,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
            )
            logger.info("deploy.sh launched (detached)")
            return jsonify({"status": "success", "message": "Deployment triggered"}), 200

        logger.info(f"Push event ignored (not {MAIN_BRANCH} branch)")
        return jsonify({"status": "ignored", "message": "Not a push to main branch"}), 200

    except Exception as e:
        logger.error(f"Webhook error: {str(e)}", exc_info=True)
        return jsonify({"error": f"Webhook processing error: {str(e)}"}), 500

@app.route("/read_card", methods=["GET", "POST"])
@app.route("/api/read_card", methods=["GET", "POST"])
@cross_origin()
@track_metrics
def read_card():
    return card_reader.read_card(lambda: get_session_folders(get_session_id())["upload_folder"])


@app.route("/extract_id", methods=["POST"])
@app.route("/api/extract_id", methods=["POST"])
@cross_origin()
@track_metrics
def extract_id():
    """Extract ID from image using OCR on a bounding box region.

    Accepts either:
    - id_box: JSON with {left, top, width, height} in pixel coords (from client-side YOLO)
    - Falls back to server-side YOLO (requires ultralytics) if no id_box provided
    """
    if id_extractor is None:
        return jsonify({"error": "OCR not available"}), 501
    image_filename = request.form.get("image_filename")
    if not image_filename:
        return jsonify({"error": "image_filename is required"}), 400

    try:
        image_filename = safe_client_filename(image_filename)
        session_id = get_session_id()
        session_data = get_session_folders(session_id)

        # Look for image in session folders
        image_path = None
        for folder_key in ["upload_folder", "processed_folder"]:
            if folder_key in session_data and session_data[folder_key]:
                potential_path = os.path.join(session_data[folder_key], image_filename)
                if os.path.exists(potential_path):
                    image_path = potential_path
                    break

        # If not found, check outputs folder which has subdirectories
        if not image_path and "outputs_folder" in session_data and session_data["outputs_folder"]:
            outputs_dir = session_data["outputs_folder"]
            for root, dirs, files in os.walk(outputs_dir):
                if image_filename in files:
                    image_path = os.path.join(root, image_filename)
                    break

        if not image_path:
            return jsonify({"error": f"Image not found: {image_filename}"}), 404

        # Check if client provided an ID bounding box (from client-side YOLO)
        id_box_json = request.form.get("id_box")

        if id_box_json:
            # Client provided the ID box — use it directly (no server-side YOLO needed)
            id_box = json.loads(id_box_json)
            img = cv2.imread(image_path)
            if img is None:
                return jsonify({"error": "Failed to load image"}), 500

            img_h, img_w = img.shape[:2]
            # Convert pixel coords to normalized coords for id_extractor
            x_c = (id_box["left"] + id_box["width"] / 2) / img_w
            y_c = (id_box["top"] + id_box["height"] / 2) / img_h
            w_norm = id_box["width"] / img_w
            h_norm = id_box["height"] / img_h

            logger.info(f"Using client-provided ID box: pixel=({id_box['left']}, {id_box['top']}, {id_box['width']}, {id_box['height']}), normalized=({x_c:.3f}, {y_c:.3f}, {w_norm:.3f}, {h_norm:.3f})")
            extraction_result = id_extractor.extract_id_from_image(image_path, (x_c, y_c, w_norm, h_norm))
            logger.info(f"Extractor result: {extraction_result}")

            if 'error' not in extraction_result and extraction_result.get('id'):
                return jsonify({
                    "success": True,
                    "id": extraction_result['id'],
                    "confidence": extraction_result['confidence']
                })
            else:
                return jsonify({
                    "success": False,
                    "error": "No ID found in the provided bounding box"
                }), 404

        # Fallback: use server-side YOLO via OrtYoloDetector (no ultralytics needed)
        yolo_model = get_cached_yolo_model()
        if yolo_model is None:
            return jsonify({"error": "No ID box provided and YOLO model not available"}), 501

        img = cv2.imread(image_path)
        if img is None:
            return jsonify({"error": "Failed to load image"}), 500

        img_h, img_w = img.shape[:2]

        # OrtYoloDetector returns dict with 'id' key containing list of detections
        if hasattr(yolo_model, 'detect'):
            # OrtYoloDetector
            detections = yolo_model.detect(img)
            id_dets = detections.get("id", [])
        else:
            # Ultralytics YOLO fallback
            results = yolo_model(image_path, conf=0.25, device='cpu', verbose=False)
            id_dets = []
            for result in results:
                if hasattr(result, 'obb') and result.obb is not None:
                    class_names = yolo_model.names
                    id_class_id = next((k for k, v in class_names.items() if v.lower() == 'id'), 5)
                    for det_idx in range(len(result.obb)):
                        if int(result.obb.cls[det_idx].item()) == id_class_id:
                            obb = result.obb.xywhr[det_idx].cpu().numpy()
                            orig_h, orig_w = result.orig_shape
                            id_dets.append({
                                "corners": None,
                                "x_c": obb[0] / orig_w,
                                "y_c": obb[1] / orig_h,
                                "w_norm": obb[2] / orig_w,
                                "h_norm": obb[3] / orig_h,
                                "conf": float(result.obb.conf[det_idx].item()),
                            })

        best_id_candidate = None
        best_conf = 0.0

        for det in id_dets:
            # Get normalized center/size from ORT corners or pre-computed values
            if "x_c" in det:
                x_c, y_c, w_norm, h_norm = det["x_c"], det["y_c"], det["w_norm"], det["h_norm"]
            else:
                corners = det["corners"]
                # Compute bounding box from corners
                min_x = float(corners[:, 0].min())
                max_x = float(corners[:, 0].max())
                min_y = float(corners[:, 1].min())
                max_y = float(corners[:, 1].max())
                x_c = ((min_x + max_x) / 2) / img_w
                y_c = ((min_y + max_y) / 2) / img_h
                w_norm = (max_x - min_x) / img_w
                h_norm = (max_y - min_y) / img_h

            logger.info(f"Server-side ID detection: normalized=({x_c:.3f}, {y_c:.3f}, {w_norm:.3f}, {h_norm:.3f})")
            extraction_result = id_extractor.extract_id_from_image(image_path, (x_c, y_c, w_norm, h_norm))
            if 'error' not in extraction_result and extraction_result.get('id'):
                if extraction_result['confidence'] > best_conf:
                    best_conf = extraction_result['confidence']
                    best_id_candidate = extraction_result['id']

        if best_id_candidate:
             return jsonify({
                 "success": True,
                 "id": best_id_candidate,
                 "confidence": best_conf
             })
        else:
            return jsonify({
                "success": False,
                "error": "No ID found in image"
            }), 404

    except Exception as e:
        logger.error(f"Error extracting ID: {str(e)}", exc_info=True)
        return jsonify({"error": str(e)}), 500



@app.route("/api/registry/import", methods=["POST"])
@app.route("/registry/import", methods=["POST"])
def api_import_registry_bundle():
    try:
        try:
            from backend.model_bundles import import_registry_bundle
        except ImportError:
            from model_bundles import import_registry_bundle
        data = request.get_json(silent=True) or {}
        result = import_registry_bundle(
            data.get("name"), data.get("version"),
            api_url=os.getenv("MODEL_API_URL", "http://127.0.0.1:8000"),
            models_dir=MODELS_DIR, repository=model_registry_repo)
        return jsonify({"success": True, "model": result}), 200
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except Exception as exc:
        logger.exception("Registry bundle import failed")
        return jsonify({"success": False, "error": str(exc)}), 502


@app.route("/predict", methods=["POST"])
@app.route("/api/predict", methods=["POST"])
@cross_origin()
@track_metrics
def api_predict():
    """Predict landmarks using registered model bundle or view_type."""
    try:
        req_data = request.get_json(silent=True) or {}
        model_version_id = (
            request.form.get("model_version_id")
            or request.form.get("model_id")
            or req_data.get("model_version_id")
            or req_data.get("model_id")
        )

        if not model_version_id:
            view_type = (
                request.form.get("view_type")
                or req_data.get("view_type")
                or "dorsal"
            ).lower()
            if view_type in ("toepad", "toepads"):
                session_data = get_session_folders(get_session_id())
                model_version_id = select_model(view_type, None, session_data["session_folder"],
                    predictor_type=request.form.get("toepad_predictor_type") or req_data.get("toepad_predictor_type", "toe")) or "lizard-toepad-v1"
            elif view_type == "lateral":
                model_version_id = "lizard-lateral-v1"
            else:
                model_version_id = "lizard-dorsal-v1"

        manifest, bundle_dir = resolve_inference_model(model_version_id)

        if not manifest:
            return jsonify({"success": False, "error": f"Model version '{model_version_id}' not found"}), 404

        img = None
        f = request.files.get("image") or request.files.get("file")
        if f:
            file_bytes = np.frombuffer(f.read(), np.uint8)
            img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if img is None:
            return jsonify({"success": False, "error": "A valid image upload is required"}), 400

        predictions = generic_pipeline_engine.predict(img, manifest, bundle_dir=bundle_dir)
        return jsonify({
            "success": True,
            "model_version_id": model_version_id,
            "model_provenance": manifest.evaluation.get("registry"),
            "predictions": predictions,
        }), 200

    except ProductionSelectionError as exc:
        return jsonify({"success": False, "error": str(exc)}), 503

    except Exception as e:
        logger.error(f"Error in /api/predict: {e}", exc_info=True)
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/models", methods=["GET"])
@app.route("/api/models", methods=["GET"])
@cross_origin()
@track_metrics
def api_list_models():
    """Returns list of published model versions & preinstalled bundles."""
    try:
        model_versions = model_registry_repo.list_model_versions()
        models_data = [
            {
                "id": mv.id,
                "project_id": mv.project_id,
                "name": mv.name,
                "created_at": mv.created_at,
                "manifest": mv.manifest.to_dict(),
            }
            for mv in model_versions
        ]

        # Include custom predictors from predictor library as custom built models
        try:
            custom_preds = predictor_library.list_predictors(PREDICTOR_LIBRARY_INDEX)
            for cp in custom_preds:
                if not any(m["id"] == cp.id for m in models_data):
                    manifest = Manifest(
                        schema_version=1,
                        id=cp.id,
                        name=cp.display_name,
                        description=f"Custom predictor model ({cp.num_parts or 'variable'} landmarks)",
                        detector=DetectorConfig(artifact="", geometry="aabb", confidence=0.25),
                        classes=[
                            ClassConfig(
                                id=0,
                                name="custom",
                                landmark_schema="custom",
                                predictor=os.path.join("custom_predictors", "files", cp.stored_filename),
                                crop_padding=0.0,
                            )
                        ],
                        landmark_schemas={"custom": LandmarkSchemaConfig(points=[f"pt_{i}" for i in range(cp.num_parts or 0)])}
                    )
                    models_data.append({
                        "id": cp.id,
                        "project_id": "custom",
                        "name": cp.display_name,
                        "created_at": cp.uploaded_at,
                        "manifest": manifest.to_dict(),
                    })
        except Exception as err:
            logger.warning(f"Could not load custom predictor library in /api/models: {err}")

        return jsonify({"success": True, "models": models_data}), 200
    except Exception as e:
        logger.error(f"Error listing models: {e}", exc_info=True)
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/models/<model_id>", methods=["DELETE"])
@app.route("/api/models/<model_id>", methods=["DELETE"])
@cross_origin()
@track_metrics
def api_delete_model(model_id):
    """Deletes a custom model version from ModelRegistryRepository or PredictorLibrary."""
    try:
        builtin_ids = {"lizard-dorsal-v1", "lizard-lateral-v1", "lizard-toepad-v1"}
        if model_id in builtin_ids:
            return jsonify({"success": False, "error": "Built-in preinstalled models cannot be deleted"}), 400

        if not model_id or os.path.basename(model_id) != model_id or model_id in (".", ".."):
            return jsonify({"success": False, "error": "Invalid model identifier"}), 400

        deleted_repo = model_registry_repo.delete_model_version(model_id)

        deleted_lib = False
        try:
            deleted_lib = predictor_library.delete_predictor(
                index_path=PREDICTOR_LIBRARY_INDEX,
                files_dir=PREDICTOR_LIBRARY_FILES,
                predictor_id=model_id,
            )
        except Exception as err:
            logger.warning(f"Error deleting predictor from library index: {err}")

        # Remove run execution directory if present
        run_dir = os.path.join(RUNS_DIR, f"job_{model_id}")
        deleted_run = os.path.exists(run_dir)
        if deleted_run:
            shutil.rmtree(run_dir)

        if deleted_repo or deleted_lib or deleted_run:
            return jsonify({"success": True, "message": f"Model {model_id} deleted successfully"}), 200
        else:
            return jsonify({"success": False, "error": "Model not found"}), 404
    except Exception as e:
        logger.error(f"Error deleting model {model_id}: {e}", exc_info=True)
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/projects", methods=["POST"])
@app.route("/api/projects", methods=["POST"])
@cross_origin()
@track_metrics
def api_create_project():
    """Creates a new project in ProjectRepository."""
    try:
        req_data = request.get_json(silent=True) or {}
        name = req_data.get("name") or request.form.get("name")
        organism = req_data.get("organism") or request.form.get("organism", "Generic")

        if not isinstance(name, str) or not name.strip():
            return jsonify({"success": False, "error": "Project name is required"}), 400

        name = " ".join(name.split())
        organism = " ".join(organism.split()) if isinstance(organism, str) else "Generic"
        if len(name) > 120 or len(organism) > 120:
            return jsonify({
                "success": False,
                "error": "Project name and organism must be 120 characters or fewer",
            }), 400

        proj = project_repo.create_project(name, organism)
        return jsonify({
            "success": True,
            "project": {
                "id": proj.id,
                "name": proj.name,
                "organism": proj.organism,
                "created_at": proj.created_at,
            }
        }), 201
    except Exception as e:
        logger.error(f"Error creating project: {e}", exc_info=True)
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/projects", methods=["GET"])
@app.route("/api/projects", methods=["GET"])
@cross_origin()
@track_metrics
def api_list_projects():
    """Lists registered projects."""
    try:
        projects = project_repo.list_projects()
        projects_data = [
            {
                "id": p.id,
                "name": p.name,
                "organism": p.organism,
                "created_at": p.created_at,
            }
            for p in projects
        ]
        return jsonify({"success": True, "projects": projects_data}), 200
    except Exception as e:
        logger.error(f"Error listing projects: {e}", exc_info=True)
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/train", methods=["POST"])
@app.route("/api/train", methods=["POST"])
@cross_origin()
@track_metrics
def api_train():
    """Submits training job using TrainingOrchestrator."""
    try:
        if request.content_length and request.content_length > TRAINING_MAX_BYTES:
            return jsonify({
                "success": False,
                "error": "Training dataset upload exceeds the configured size limit",
            }), 413
        req_data = request.get_json(silent=True) or {}
        project_id = (
            req_data.get("project_id")
            or request.form.get("project_id")
            or "default"
        )
        if not isinstance(project_id, str) or not project_id or len(project_id) > 128:
            return jsonify({"success": False, "error": "Invalid project identifier"}), 400
        dataset_dict = req_data.get("dataset")
        config = req_data.get("config") or {}
        if not config and request.form.get("config"):
            config = json.loads(request.form["config"])
        if not isinstance(config, dict):
            return jsonify({"success": False, "error": "Training config must be an object"}), 400
        if (
            app.config.get("TESTING")
            and os.getenv("MOCK_TRAINING", "").lower() in ("1", "true", "yes")
        ):
            config["mock"] = True
        elif config.get("mock") and not app.config.get("TESTING"):
            return jsonify({"success": False, "error": "Mock training is test-only"}), 400

        numeric_limits = {
            "epochs": (1, 1000, int),
            "padding": (0.0, 2.0, float),
            "box_jitter": (0.0, 0.5, float),
            "test_split": (0.0, 0.5, float),
            "confidence": (0.0, 1.0, float),
            "nu": (0.000001, 1.0, float),
            "tree_depth": (1, 10, int),
            "cascade_depth": (1, 50, int),
            "oversampling_amount": (1, 100, int),
            "feature_pool_size": (10, 10000, int),
            "num_test_splits": (1, 1000, int),
        }
        for option, (minimum, maximum, converter) in numeric_limits.items():
            if option not in config:
                continue
            if isinstance(config[option], bool):
                return jsonify({"success": False, "error": f"Invalid value for {option}"}), 400
            try:
                value = converter(config[option])
            except (TypeError, ValueError, OverflowError):
                return jsonify({"success": False, "error": f"Invalid value for {option}"}), 400
            if not math.isfinite(float(value)) or value < minimum or value > maximum:
                return jsonify({
                    "success": False,
                    "error": f"{option} must be between {minimum} and {maximum}",
                }), 400
            config[option] = value
        model_name = (
            req_data.get("model_name")
            or req_data.get("name")
            or request.form.get("model_name")
            or request.form.get("name")
            or config.get("model_name")
            or config.get("name")
        )
        if model_name:
            if not isinstance(model_name, str):
                return jsonify({"success": False, "error": "Model name must be text"}), 400
            model_name = " ".join(model_name.split()).strip()
            if not model_name or len(model_name) > 120:
                return jsonify({
                    "success": False,
                    "error": "Model name must contain 1 to 120 characters",
                }), 400
            config["model_name"] = model_name
        if config.get("base_model") not in (None, "yolov8n-obb.pt"):
            return jsonify({
                "success": False,
                "error": "Unsupported detector base model",
            }), 400

        uploaded_files = []
        seen_uploads = set()
        for field_name in ("dataset_files", "dataset", "file", "images"):
            for uploaded in request.files.getlist(field_name):
                if not uploaded or not uploaded.filename or id(uploaded) in seen_uploads:
                    continue
                seen_uploads.add(id(uploaded))
                uploaded_files.append((uploaded.filename, uploaded.read()))

        source_files = {}
        if uploaded_files:
            parsed_package = parse_dataset_package(uploaded_files)
            dataset_dict = parsed_package.dataset.to_dict()
            source_files = parsed_package.source_files

        if isinstance(dataset_dict, dict) and "content" in dataset_dict and not dataset_dict.get("images"):
            content = dataset_dict["content"]
            if content and isinstance(content, str):
                if "<dataset>" in content or "<xml" in content:
                    canonical_ds = DlibXMLImporter.parse_string(content)
                    dataset_dict = canonical_ds.to_dict()
                elif "LM=" in content or "lm=" in content or "IMAGE=" in content:
                    canonical_ds = TPSImporter.parse_string(content)
                    dataset_dict = canonical_ds.to_dict()

        if not dataset_dict and "dataset" in request.form:
            try:
                dataset_dict = json.loads(request.form["dataset"])
            except Exception:
                dataset_dict = None

        if not dataset_dict:
            f = request.files.get("dataset") or request.files.get("file")
            if f:
                content = f.read().decode("utf-8", errors="ignore")
                if "<dataset>" in content or "<xml" in content:
                    canonical_ds = DlibXMLImporter.parse_string(content)
                    dataset_dict = canonical_ds.to_dict()
                elif "LM=" in content or "lm=" in content or "IMAGE=" in content:
                    canonical_ds = TPSImporter.parse_string(content)
                    dataset_dict = canonical_ds.to_dict()

        if not dataset_dict:
            return jsonify({"success": False, "error": "A dataset with images is required"}), 400

        canonical_dataset = CanonicalDataset.from_dict(dataset_dict)
        if len(canonical_dataset.images) < 2:
            raise ValueError("Training requires at least two annotated images")
        validate_training_dataset(canonical_dataset)

        job_id = training_orchestrator.submit_job(
            project_id=project_id,
            dataset_dict=dataset_dict,
            config=config,
            source_files=source_files,
        )
        return jsonify({
            "success": True,
            "job_id": job_id,
            "message": "Training job submitted successfully",
        }), 200
    except TrainingBusyError as e:
        return jsonify({"success": False, "error": str(e)}), 409
    except (KeyError, TypeError, ValueError, ET.ParseError, json.JSONDecodeError) as e:
        logger.info(f"Invalid training request: {e}")
        return jsonify({"success": False, "error": str(e)}), 400
    except Exception as e:
        logger.error(f"Error submitting training job: {e}", exc_info=True)
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/train/<job_id>", methods=["GET"])
@app.route("/api/train/<job_id>", methods=["GET"])
@cross_origin()
@track_metrics
def api_train_job_status(job_id):
    """Returns training job status (status, stage, progress, metrics)."""
    try:
        status_info = training_orchestrator.get_status(job_id)
        return jsonify({
            "success": True,
            "job_id": job_id,
            "status": status_info.get("status", "unknown"),
            "stage": status_info.get("stage", ""),
            "progress": status_info.get("progress", 0.0),
            "metrics": status_info.get("metrics", {}),
            "error": status_info.get("error"),
        }), 200
    except Exception as e:
        logger.error(f"Error getting train status for job {job_id}: {e}", exc_info=True)
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/train/<job_id>/cancel", methods=["POST"])
@app.route("/api/train/<job_id>/cancel", methods=["POST"])
@cross_origin()
@track_metrics
def api_cancel_train_job(job_id):
    """Cancels a running training job."""
    try:
        success = training_orchestrator.cancel_job(job_id)
        return jsonify({
            "success": success,
            "job_id": job_id,
            "message": "Training job cancelled successfully" if success else "Job not found or already finished",
        }), 200
    except Exception as e:
        logger.error(f"Error cancelling train job {job_id}: {e}", exc_info=True)
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/dataset/derive-boxes", methods=["POST"])
@app.route("/api/dataset/derive-boxes", methods=["POST"])
@cross_origin()
@track_metrics
def api_derive_boxes():
    """Previews padded bounding box extents for TPS datasets."""
    try:
        if request.content_length and request.content_length > TRAINING_MAX_BYTES:
            return jsonify({
                "success": False,
                "error": "Training dataset upload exceeds the configured size limit",
            }), 413
        padding = 0.2
        content = None

        uploaded_files = []
        seen_uploads = set()
        for field_name in ("dataset_files", "dataset", "file", "images"):
            for uploaded in request.files.getlist(field_name):
                if not uploaded or not uploaded.filename or id(uploaded) in seen_uploads:
                    continue
                seen_uploads.add(id(uploaded))
                uploaded_files.append((uploaded.filename, uploaded.read()))

        if request.is_json:
            req_data = request.get_json() or {}
            content = req_data.get("tps_content") or req_data.get("content")
            if "padding" in req_data:
                padding = float(req_data["padding"])
        else:
            content = request.form.get("tps_content") or request.form.get("content")
            if "padding" in request.form:
                padding = float(request.form["padding"])

        if uploaded_files:
            parsed_package = parse_dataset_package(uploaded_files)
            dataset = parsed_package.dataset
        else:
            if not content:
                return jsonify({"success": False, "error": "No dataset provided"}), 400
            if "<dataset" in content or "<xml" in content:
                dataset = DlibXMLImporter.parse_string(content)
            else:
                dataset = TPSImporter.parse_string(content)

        if not math.isfinite(padding) or padding < 0 or padding > 2:
            return jsonify({
                "success": False,
                "error": "padding must be between 0 and 2",
            }), 400

        dataset = padded_preview(dataset, padding)
        validation_errors = []
        try:
            if len(dataset.images) < 2:
                raise ValueError("Training requires at least two annotated images")
            validate_training_dataset(dataset)
        except ValueError as validation_error:
            validation_errors.append(str(validation_error))

        derived_images = []
        for img in dataset.images:
            img_objs = []
            for obj in img.objects:
                obj_dict = obj.to_dict()
                img_objs.append(obj_dict)
            derived_images.append({
                "image_id": img.image_id,
                "file_path": img.file_path,
                "width": img.width,
                "height": img.height,
                "objects": img_objs,
            })

        return jsonify({
            "success": True,
            "padding": padding,
            "images": derived_images,
            "total_images": len(derived_images),
            "total_objects": sum(len(img["objects"]) for img in derived_images),
            "training_ready": not validation_errors,
            "validation_errors": validation_errors,
        }), 200
    except (KeyError, TypeError, ValueError, ET.ParseError, json.JSONDecodeError) as e:
        logger.info(f"Invalid dataset preview request: {e}")
        return jsonify({"success": False, "error": str(e)}), 400
    except Exception as e:
        logger.error(f"Error deriving boxes: {e}", exc_info=True)
        return jsonify({"success": False, "error": str(e)}), 500


# Make sure your app runs on the correct host and port if started directly
if __name__ == "__main__":
    if "--run-training-job" in sys.argv:
        job_arg_index = sys.argv.index("--run-training-job") + 1
        if job_arg_index >= len(sys.argv):
            raise SystemExit("--run-training-job requires a job directory")
        if __package__:
            from backend.training.runner import (
                run_training_pipeline,
                start_parent_watchdog,
                update_status,
            )
        else:
            from training.runner import (
                run_training_pipeline,
                start_parent_watchdog,
                update_status,
            )

        training_job_dir = os.path.abspath(sys.argv[job_arg_index])
        start_parent_watchdog()
        try:
            run_training_pipeline(training_job_dir)
        except Exception as training_error:
            logger.exception("Training subprocess failed")
            update_status(
                training_job_dir,
                status="failed",
                stage=f"Failed: {training_error}",
                progress=0.0,
                error=str(training_error),
            )
            raise SystemExit(1) from training_error
    else:
        watch_parent_process()
        port = int(os.getenv("API_PORT", 3005))
        app.run(host=get_bind_host(), port=port)
