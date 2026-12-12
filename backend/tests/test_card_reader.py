"""Exercise the optional card reader without loading models or the application DB."""

from pathlib import Path
import subprocess
import sys

from flask import Flask, request
import pytest

import card_reader


@pytest.fixture
def web(tmp_path, monkeypatch):
    for key in ("CARD_OCR_ROOT", "CARD_OCR_PYTHON", "CARD_OCR_WEIGHTS"):
        monkeypatch.delenv(key, raising=False)
    app = Flask(__name__)
    app.testing = True
    uploads = tmp_path / "uploads"
    uploads.mkdir()

    @app.route("/api/read_card", methods=["GET", "POST"])
    def endpoint():
        return card_reader.read_card(lambda: uploads / request.headers["X-Session-ID"])

    return app.test_client()


@pytest.fixture
def configured(web, tmp_path, monkeypatch):
    root = tmp_path / "id-card-parsing"
    for name in ("card_pipeline/__main__.py", "models/yolo11m_obb/best.pt",
                 "template/field_template.json", "template/template.jpg", "template/ocr_rules.json"):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    monkeypatch.setenv("CARD_OCR_ROOT", str(root))
    monkeypatch.setenv("CARD_OCR_PYTHON", sys.executable)

    (root / "card_pipeline/__main__.py").write_text("""
import json
from pathlib import Path
import sys
def arg(flag):
    return sys.argv[sys.argv.index(flag) + 1]
assert sys.argv[1] == "run"
assert Path(arg("--weights")).is_file()
assert Path(arg("--rules")).is_file()
assert arg("--canvas-size") == "1024"
assert arg("--device") == arg("--ocr-device") == "cpu"
image, = Path(arg("--data-dir")).iterdir()
assert image.stem == "scan" and image.suffix in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
out = Path(arg("--output"))
Path("last_tmp").write_text(str(out.parent))
case = image.read_text()
status = "ok" if case == "complete" else case
if status == "setup_failed":
    sys.exit(1)
(out / "scans/scan").mkdir(parents=True)
scan = {"scan_id": "scan", "status": status, "fields": [], "values": None, "error": "private"}
if status == "ok":
    (out / "scans/scan/card.png").write_bytes(b"png")
    scan["fields"] = [
        {"name": "id", "crop_type": "field", "status": "ok", "text": "007", "raw_text": "007?"},
        {"name": "cb_m", "crop_type": "checkbox", "status": "ok", "checked": None},
        {"name": "cb_f", "crop_type": "checkbox", "status": "ok", "checked": False},
        {"name": "time", "crop_type": "field", "status": "error", "error": "private"},
    ]
    if case == "complete":
        scan["fields"].pop()
    scan["values"] = {"id": "007", "time": None}
(out / "predictions.json").write_text(json.dumps({"version": 1, "scans": [scan]}))
sys.exit(0 if case == "complete" else 1)
""")
    uploads = tmp_path / "uploads" / "alpha"
    uploads.mkdir()
    (uploads / "Lizard 1.2.JPG").write_text("ok")
    (uploads / "other.jpg").write_text("no_card")
    (uploads / "bad.jpg").write_text("setup_failed")
    return root


def post(web, name="Lizard 1.2.JPG", session="alpha"):
    return web.post("/api/read_card", headers={"X-Session-ID": session}, json={"filename": name})


def test_disabled_and_incomplete_installation(web, monkeypatch, configured):
    assert web.get("/api/read_card").json == {"available": True}
    monkeypatch.setenv("CARD_OCR_WEIGHTS", str(configured / "missing.pt"))
    assert web.get("/api/read_card").json == {"available": False}
    monkeypatch.delenv("CARD_OCR_ROOT")
    assert post(web).status_code == 501


def test_aligned_card_and_partial_results_survive_cli_exit_one(web, configured):
    result = post(web)
    assert result.status_code == 200
    assert result.json["card_image"] == "data:image/png;base64,cG5n"
    scan = result.json["scan"]
    assert scan["scan_id"] == "Lizard 1.2"
    assert scan["status"] == "ok"
    assert scan["fields"][0]["raw_text"] == "007?"
    assert scan["values"]["id"] == "007"
    assert scan["fields"][1]["checked"] is None
    assert scan["fields"][2]["checked"] is False
    assert scan["fields"][3]["status"] == "error"
    assert b"private" not in result.data
    assert not Path((configured / "last_tmp").read_text()).exists()


def test_no_card_is_distinct_from_setup_failure(web, configured):
    result = post(web, "other.jpg")
    assert result.status_code == 200
    assert result.json == {"scan": {"scan_id": "other", "status": "no_card", "fields": [], "values": None}}
    assert post(web, "bad.jpg").status_code == 502
    assert not Path((configured / "last_tmp").read_text()).exists()


def test_only_original_in_active_session_can_be_read(web, configured):
    assert post(web, session="beta").status_code == 404
    for invalid in (None, 42, "../alpha/other.jpg", r"..\alpha\other.jpg", "labels.json"):
        assert post(web, invalid).status_code == 400
    assert not (configured / "last_tmp").exists()


@pytest.mark.parametrize("extension", ["jpg", "jpeg", "png", "tif", "tiff"])
def test_supported_formats_return_successful_predictions(web, tmp_path, configured, extension):
    name = "original." + extension
    (tmp_path / "uploads" / "alpha" / name).write_text("complete")
    result = post(web, name)
    assert result.status_code == 200
    assert result.json["scan"]["scan_id"] == "original"
    assert result.json["scan"]["values"]["id"] == "007"


def test_busy_and_timeout_release_the_reader(web, configured, monkeypatch):
    with card_reader._reader_lock:
        assert post(web).status_code == 429

    def expire(args, **kwargs):
        raise subprocess.TimeoutExpired(args, kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", expire)
    assert post(web).status_code == 504
    assert not card_reader._reader_lock.locked()
