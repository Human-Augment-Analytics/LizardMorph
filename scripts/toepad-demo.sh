#!/usr/bin/env bash
# Reproduce the Toepad View demo from public assets, leaving existing models alone.
set -euo pipefail
cd "$(dirname "$0")/.."
revision=bd85c7ce34761fd052b210719459baa363e5af1b
demo="$PWD/tmp/toepad-demo"
export CARD_OCR_ROOT="$demo/$revision/id-card-parsing"
export CARD_OCR_PYTHON="$CARD_OCR_ROOT/.venv/bin/python"
export CARD_OCR_WEIGHTS="$CARD_OCR_ROOT/models/yolo11m_obb/best.pt"
models="$demo/models/lizard-toe-pad"
export TOEPAD_YOLO_MODEL="$models/yolo_obb_6class_h7_int8.onnx"
export TOEPAD_TOE_PREDICTOR="$models/ml_morph_best.dat"
export TOEPAD_FINGER_PREDICTOR="$TOEPAD_TOE_PREDICTOR"
export TOEPAD_SCALE_PREDICTOR="$models/lizard_scale.dat"
export ID_EXTRACTOR_MODEL="$TOEPAD_YOLO_MODEL" ENABLE_ID_OCR=true OMP_NUM_THREADS=1
export SESSION_DIR="$demo/sessions" DB_PATH="$demo/lizardmorph.db"
export MODELS_DIR="$demo/models" RUNS_DIR="$demo/runs" PREDICTOR_LIBRARY_DIR="$demo/predictors"

case "${1:-}" in
    dev)
        if [[ ! -x "$CARD_OCR_PYTHON" || ! -s "$CARD_OCR_WEIGHTS" || ! -s "$TOEPAD_YOLO_MODEL" ||
              ! -s "$TOEPAD_TOE_PREDICTOR" || ! -s "$TOEPAD_SCALE_PREDICTOR" ]]; then
            echo "Run make setup-toepad-demo first." >&2
            exit 1
        fi
        exec make dev
        ;;
    setup) ;;
    *) echo "Usage: $0 setup | dev" >&2; exit 2 ;;
esac

for tool in git curl tar unzip shasum uv magick; do
    command -v "$tool" >/dev/null || { echo "Missing demo prerequisite: $tool" >&2; exit 1; }
done
mkdir -p "$demo"
work=$(mktemp -d "$demo/build.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
if [[ ! -d "$CARD_OCR_ROOT" ]]; then
    # Only extract the reader. No training environment or branch checkout is needed.
    git init --quiet --bare "$work/reader.git"
    git -C "$work/reader.git" fetch --quiet --depth=1 --no-tags --filter=blob:none \
        https://github.com/Human-Augment-Analytics/Lizard_Toepads.git "$revision"
    mkdir "$work/source"
    git -C "$work/reader.git" archive "$revision" id-card-parsing | tar -xf - -C "$work/source"
    mv "$work/source" "$demo/$revision"
fi
bash "$CARD_OCR_ROOT/setup-reader.sh"

curl --fail --silent --show-error --location --retry 2 \
    https://github.com/Human-Augment-Analytics/LizardMorph/releases/download/models/models.tar.gz \
    --output "$work/models.tar.gz"
(
    cd "$work"
    echo '5e5f4bcfa3e69a13dd99c0168fbaf7db0daa3f76cc3c5361ebc3404557395007  models.tar.gz' | shasum -a 256 -c -
    tar -xzf models.tar.gz -C "$demo" models/lizard-toe-pad/yolo_obb_6class_h7_int8.onnx \
        models/lizard-toe-pad/ml_morph_best.dat models/lizard-toe-pad/lizard_scale.dat
)

# Place the supplied blank tag at scan scale for a real detector and OCR check.
mkdir "$work/input"
magick -size 4096x4096 xc:white \( "$CARD_OCR_ROOT/template/template.jpg" -resize 1024x \) \
    -geometry +32+2170 -composite -colorspace Gray -quality 92 "$work/input/blank.jpg"
(
    cd "$CARD_OCR_ROOT"
    "$CARD_OCR_PYTHON" -E -s -m card_pipeline run --data-dir "$work/input" \
        --output "$work/result" --weights "$CARD_OCR_WEIGHTS" --canvas-size 1024 \
        --rules template/ocr_rules.json --device cpu --ocr-device cpu
)
mv "$work/input/blank.jpg" "$demo/blank.jpg"
echo "Upload $demo/blank.jpg in Toepad View after starting make dev-toepad-demo."
