"""Run one uploaded scan through the optional Lizard_Toepads card_pipeline CLI."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
from dataclasses import dataclass

from flask import current_app, request


_TIMEOUT = 120
_reader_lock = threading.Lock()


@dataclass(frozen=True)
class CardReader:
    root: Path
    python: Path
    weights: Path

    @classmethod
    def configured(cls) -> CardReader | None:
        root = Path(os.getenv("CARD_OCR_ROOT", ""))
        python = Path(os.getenv("CARD_OCR_PYTHON", ""))
        weights = Path(os.getenv("CARD_OCR_WEIGHTS", root / "models/yolo11m_obb/best.pt"))
        files = (
            python, weights, root / "card_pipeline/__main__.py",
            root / "template/field_template.json", root / "template/template.jpg",
            root / "template/ocr_rules.json",
        )
        if not all(path.is_absolute() and path.is_file() for path in files):
            return None
        if not os.access(python, os.X_OK):
            return None
        return cls(root, python, weights)

    def run(self, image: Path) -> dict:
        with tempfile.TemporaryDirectory(prefix="toepad-card-") as tmp:
            inputs = Path(tmp) / "inputs"
            inputs.mkdir()
            # The CLI limits scan IDs to letters, digits, hyphens and underscores.
            # Snapshot only this original, including when history is cleared mid-run.
            shutil.copyfile(image, inputs / ("scan" + image.suffix.lower()))
            output = Path(tmp) / "output"
            result = subprocess.run(
                [
                    str(self.python), "-E", "-s", "-m", "card_pipeline", "run",
                    "--weights", str(self.weights), "--data-dir", str(inputs),
                    "--output", str(output), "--canvas-size", "1024",
                    "--rules", "template/ocr_rules.json", "--device", "cpu", "--ocr-device", "cpu",
                ],
                cwd=self.root, timeout=_TIMEOUT, stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            # Exit 1 also denotes a valid scan with no card or failed fields.
            if result.returncode not in (0, 1):
                raise ValueError("Card pipeline stopped unexpectedly")
            return _prediction(output, image.stem)


def _prediction(output: Path, scan_id: str) -> dict:
    payload = json.loads((output / "predictions.json").read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("version") != 1:
        raise ValueError("Unsupported card prediction format")
    scan, = payload["scans"]
    if scan["scan_id"] != "scan" or not isinstance(scan["fields"], list):
        raise ValueError("Unexpected card prediction")
    # Do not return temporary file paths or raw exception messages to the browser.
    fields = [
        {key: field[key] for key in ("name", "crop_type", "status", "text", "raw_text", "checked")
         if key in field}
        for field in scan["fields"]
    ]
    response = {"scan": {
        "scan_id": scan_id, "status": scan["status"], "fields": fields, "values": scan["values"],
    }}
    if scan["status"] == "ok":
        card = (output / "scans/scan/card.png").read_bytes()
        response["card_image"] = "data:image/png;base64," + base64.b64encode(card).decode("ascii")
    return response


def read_card(upload_folder):
    """Resolve the caller's session lazily so capability checks never create sessions."""
    reader = CardReader.configured()
    if request.method in ("GET", "HEAD"):
        return {"available": reader is not None}
    if reader is None:
        return {"error": "Card reading is not configured on this server."}, 501

    data = request.get_json(silent=True)
    name = data.get("filename") if isinstance(data, dict) else None
    if (not isinstance(name, str) or not name or len(name) > 255
            or any(ch in name for ch in ("/", "\\", ":", "\x00"))
            or Path(name).suffix.lower() not in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}):
        return {"error": "Choose an uploaded JPEG, PNG or TIFF scan."}, 400

    image = Path(upload_folder()) / name
    if image.is_symlink() or not image.is_file():
        return {"error": "Scan not found in this session."}, 404
    if not _reader_lock.acquire(blocking=False):
        return {"error": "Another card is being read. Try again shortly."}, 429
    try:
        return reader.run(image)
    except subprocess.TimeoutExpired:
        return {"error": "Card reading timed out. Try again or check the server setup."}, 504
    except (OSError, ValueError, TypeError, KeyError):
        current_app.logger.exception("Failed to read card pipeline results")
        return {"error": "Card reading failed. Check the server's OCR setup."}, 502
    finally:
        _reader_lock.release()
