# Reproduce the Spring 2026 tag demo

Use **Toepad View** to compare a handwritten collection tag with the reader’s
draft, correct a field and check the exported record. The workflow uses the
[reader in Lizard_Toepads](https://github.com/Human-Augment-Analytics/Lizard_Toepads/tree/bd85c7ce34761fd052b210719459baa363e5af1b/id-card-parsing).
It runs on CPU and stays off in a normal LizardMorph launch.

## Start from a fresh checkout

Use a Mac with Apple silicon or a Linux x86-64 development machine. Install
Git, Make, Bash, curl, tar, unzip, shasum, ImageMagick 7 (`magick`),
[uv](https://docs.astral.sh/uv/), Node.js 22.15.0, npm and a C++ compiler for
dlib. On macOS, use the Xcode command line tools. On Linux, install Tesseract
for the separate printed specimen number reader. Use free ports 3005 and 5173.

```sh
git clone https://github.com/Human-Augment-Analytics/LizardMorph.git
cd LizardMorph
make setup-backend setup-frontend
make setup-toepad-demo
make dev-toepad-demo
```

Open [Toepad View](http://localhost:5173/#/toepads). If Vite reports a different
port, open the URL it prints and choose **Toepad View**. Leave the terminal
running. For later sessions run only `make dev-toepad-demo` from the repo root.
Use Ctrl+C to stop both servers.

The demo keeps its session files and database under `tmp/toepad-demo/`.
Use a fresh browser session to keep practice and field scans separate.
The first setup needs an internet connection and several GB of free space.
The backend uses Python 3.10. The demo installs the card reader in a separate
Python 3.11 environment under `tmp/toepad-demo/`. It downloads the public
[model archive](https://github.com/Human-Augment-Analytics/LizardMorph/releases/tag/models),
checks its SHA-256 and extracts the INT8 detector, landmark predictor and ruler
predictor. It then puts a copy of the blank form on a white canvas and reads
it with the real detector and PaddleOCR. Look for `blank: ok` and 16 recognized
text fields. The nine checkbox results are counted separately. These counts
confirm that processing finished. Review the readings for accuracy. No PACE or MLflow setup is needed.

## Follow the six steps

1. **Upload the scan.** Choose **Upload Toepad Scans** and select
   `tmp/toepad-demo/blank.jpg`. This practice image has a new-style tag and no
   animal. Expect missing landmarks. For a real scan, compare the printed
   specimen number with the filename and keep the leading zeros.
2. **Read the tag.** Select **Read ID card** above the image. Wait for the
   aligned form to appear on the left and the draft fields on the right.
   The confidence next to the printed specimen number applies only to that number.
3. **Check the draft.** Compare each field and checkbox against the image.
   The handwritten recapture ID is separate from the printed number. Use
   **Uncertain** for an unclear mark. A blank field can mean missed handwriting.
4. **Correct Perch.** For the blank practice form, type `BRANCH` as a test
   value. Keep this practice export separate from research data. For a real
   tag, enter only what the source supports.
5. **Save and recheck.** Select **Save corrections**, then **Review ID card**.
   Confirm the value persisted and choose **Close**. Landmark approval is
   independent of tag edits.
6. **Export the record.** Choose **Export All Data** before leaving the page.
   Open the downloaded ZIP and check both files below. The export includes all
   loaded scans and any untouched draft values. Export again after further edits.

| File | Field | What to check |
| --- | --- | --- |
| `cards.csv` | `scan_id`, `perch` | The input stem and the edited value `BRANCH`. Import IDs as text. |
| `cards.json` | `entries.perch` | The same saved value as the CSV. |
| `cards.json` | `scan.values.perch` | The original suggestion, before you edited it. |

On the blank practice form, the original Perch value should be empty. The ZIP
can omit landmark files when no points were detected. Keep the original scan
alongside the ZIP. The card JSON omits the aligned image.

## Use the lab scan from the recording

The recording used an authorized copy of Spring 2026 specimen 0038. The lab
scan is not distributed here. On macOS, start from the original 20,400 × 10,644
JPEG and create a smaller copy in a new folder. The example uses the original
filename from that collection. Replace the source path with your own.

```sh
sample=$(mktemp -d)
sips -s format jpeg -s formatOptions 95 -Z 4600 "/path/to/0038 (2).jpg" --out "$sample/0038.jpg"
shasum -a 256 "$sample/0038.jpg"
open "$sample"
```

The recorded copy measured 4,600 × 2,400 and had SHA-256
`313273af2118884365dc5c09f02a59c269cdd97d5c8728da0fdaf7a901acaf6d`.
Start with an empty history and upload only that copy. In the recording the
reader suggested `RRANCH` for **Perch**. The tag says Branch, so the saved
value was `BRANCH`. The **Flag** field was blank despite visible writing.
Check the source before using that value. The specimen still needed landmark
review. Model and image changes can affect the draft.

## Configure a reader you already have

For custom deployments, use the reader's
[setup instructions](https://github.com/Human-Augment-Analytics/Lizard_Toepads/blob/bd85c7ce34761fd052b210719459baa363e5af1b/id-card-parsing/README.md#setup)
in a separate clone. In the shell where you start LizardMorph, set

```sh
export CARD_OCR_ROOT="/absolute/path/to/Lizard_Toepads/id-card-parsing"
export CARD_OCR_PYTHON="$CARD_OCR_ROOT/.venv/bin/python"
```

The default detector is `$CARD_OCR_ROOT/models/yolo11m_obb/best.pt`. Set
`CARD_OCR_WEIGHTS` to an absolute path for a different compatible detector.
Use the regular LizardMorph setup for the other models if you skip the demo
targets. Restart without `CARD_OCR_ROOT` to disable the reader.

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

## Troubleshooting

If the button is missing, check that you started `make dev-toepad-demo`.
Visit [the reader status endpoint](http://localhost:5173/api/read_card).
If it reports false, rerun `make setup-toepad-demo` and restart the app.
If the reader is available but fails to load, run the CLI check above with
the same environment. For the bundled demo environment, use
`CARD_OCR_ROOT="$PWD/tmp/toepad-demo/bd85c7ce34761fd052b210719459baa363e5af1b/id-card-parsing"`
and `CARD_OCR_PYTHON="$CARD_OCR_ROOT/.venv/bin/python"` from the LizardMorph root.

### Backend behavior

- `GET /api/read_card` returns `{"available":true}` when the executable and required files are present. This quick check skips model loading.
- `POST /api/read_card` accepts JSON such as `{"filename":"blank.jpg"}` with the usual `X-Session-ID`. It reads only that session's original upload. Both routes also accept the unprefixed path `/read_card`.
- Each read runs on CPU with a 120-second timeout and a limit of one request per backend process. A busy reader returns HTTP 429. HTTP 501 means setup is incomplete. For HTTP 502 or 504, repeat the CLI check above with the same environment to see diagnostic output.
- The response contains the original filename stem, scan status, text fields, checkbox states, typed values and the aligned card PNG when available. The backend removes temporary inputs and results at the end of each read. Treat card images and exported data as specimen records.
