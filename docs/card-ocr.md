# Reading specimen cards in Toepads

The optional reader runs [Lizard_Toepads PR 20](https://github.com/Human-Augment-Analytics/Lizard_Toepads/pull/20) on one original upload at a time. It detects and aligns the collection card, reads handwritten fields and estimates checkbox states. Check the suggestions against the aligned card before using them. A blank or uncertain result needs review. A failed alignment produces no readings.

The reader is off by default. Landmark prediction, specimen ID reading and MLflow model selection remain available with the reader disabled. The additional detector, Python environment and PaddleOCR model live outside LizardMorph.

In Toepads, open a full specimen scan and choose **Read ID card**. Compare the suggestions with the card, edit any incorrect text or checkboxes and choose **Save corrections**. Use **Review ID card** to revisit the same draft. Card corrections leave landmark verification unchanged.

## Set up a local reader

These commands use a POSIX shell, Git, unzip and uv. Start in a local clone of Lizard_Toepads with access to its GitHub origin. This extracts the tested source into a **new** directory without changing the checkout. Keep that directory in place while using the reader.

```sh
git fetch origin refs/pull/20/head
mkdir -p "$HOME/lizard-card-9fabe8d"
git archive 9fabe8dbe3902ca4d88d1a3a68ab1f9ac97fa0b2 id-card-parsing |
  tar -xf - -C "$HOME/lizard-card-9fabe8d"
export CARD_OCR_ROOT="$HOME/lizard-card-9fabe8d/id-card-parsing"
export CARD_OCR_PYTHON="$CARD_OCR_ROOT/.venv/bin/python"
cd "$CARD_OCR_ROOT"
unzip -n models/lizard_id_card_yolo11m_obb.zip best.pt -d models/yolo11m_obb
uv venv --python 3.11 .venv
printf 'opencv-python\n' | uv pip install --python "$CARD_OCR_PYTHON" \
  --excludes - -r requirements.txt ultralytics==8.4.235
```

Ultralytics supplies the YOLO detector. Excluding its default OpenCV package keeps the single `opencv-contrib-python` wheel specified by the card project. The default weights are `$CARD_OCR_ROOT/models/yolo11m_obb/best.pt`. Set `CARD_OCR_WEIGHTS` to an absolute path to use another compatible detector.

### Check the model before a demo

Use a trusted full scan showing the entire printed form. The first call downloads PaddleOCR's English recognition model into the reader environment, which must be writable. The following check uses a private temporary directory and removes its copy of the scan and all crops when it finishes.

```sh
(
  cd "$CARD_OCR_ROOT" || exit 1
  work=$(mktemp -d) || exit 1
  trap 'rm -rf "$work"' EXIT
  mkdir "$work/input"
  cp /path/to/full-scan.jpg "$work/input/scan.jpg" || exit 1
  "$CARD_OCR_PYTHON" -E -s -m card_pipeline run \
    --data-dir "$work/input" --output "$work/output" \
    --weights "${CARD_OCR_WEIGHTS:-models/yolo11m_obb/best.pt}" \
    --canvas-size 1024 --rules template/ocr_rules.json --device cpu --ocr-device cpu
)
```

Look for `scan: ok` and check the field counts. A crop of an isolated toe cannot exercise this workflow. If the CLI reports `alignment_failed`, try a sharper scan of a card matching the blank form in `template/template.jpg`. The CLI also exits with code 1 for a partial result. The app keeps usable fields and marks the rest for review.

## Connect the app

Start the LizardMorph backend as usual from its own checkout, with the two exported path variables in its environment. Use the LizardMorph Python environment to start Flask. Only the card subprocess uses the separate reader environment. On a later launch, export the two paths again or set them in the backend's local environment file. Restart without `CARD_OCR_ROOT` to disable the feature.

### Backend behavior

- `GET /api/read_card` returns `{"available":true}` when the executable and required files are present. This quick check skips model loading.
- `POST /api/read_card` accepts JSON such as `{"filename":"0001.jpg"}` with the usual `X-Session-ID`. It reads only that session's original upload. Both routes also accept the unprefixed path `/read_card`.
- Each read runs on CPU with a 120-second timeout and a limit of one request per backend process. A busy reader returns HTTP 429. HTTP 501 means setup is incomplete. For HTTP 502 or 504, repeat the CLI check above with the same environment to see diagnostic output.
- The response contains the original filename stem, scan status, text fields, checkbox states, typed values and the aligned card PNG when available. The backend removes temporary inputs and results at the end of each read. Treat card images and exported data as specimen records.

## What the ZIP contains

After a successful read, **Export All Data** includes the current draft even if you made no corrections. In `cards.csv`, each row includes the image name, source scan ID and current field values. Checkboxes use `true`, `false` or `uncertain`. In `cards.json`, `scan` retains the OCR output and field statuses while `entries` contains the editable values. The aligned image is excluded. A blank card used for testing can export these files without any landmark coordinates.

The sample scans collected on older forms can still be used for landmarking. A card alignment failure on those forms is expected. A successful test on a blank form checks detection and field routing only. Verify handwritten values on completed cards from the relevant collection before using OCR results for analysis.
