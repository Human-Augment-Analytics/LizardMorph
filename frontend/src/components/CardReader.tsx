import { useEffect, useId, useLayoutEffect, useRef, useState } from "react";
import type { ResolvedTheme } from "../contexts/theme";
import { getTokens } from "../contexts/themeTokens";
import { cardReaderAvailable, readCard, type CardResult } from "../services/CardReader";
import "./CardReader.css";

interface CardReaderProps {
  filename: string;
  theme: ResolvedTheme;
  result?: CardResult;
  onResult: (result: CardResult) => void;
}

const labels: Record<string, string> = {
  id: "Recapture ID", svl: "SVL", tb: "Tb", ta: "Ta", ph: "PH", pw: "PW",
  cb_m: "Male", cb_f: "Female", cb_j: "Juvenile", cb_fill_in: "Other species",
  txt_fill_in: "Species name", extra_line: "Notes",
};

type ReviewProps = Required<CardReaderProps> & { onDismiss: () => void };

export function CardReviewDialog({ filename, theme, result, onResult, onDismiss }: ReviewProps) {
  const dialog = useRef<HTMLDialogElement>(null);
  const title = useId();
  const instructions = useId();
  const [entries, setEntries] = useState(result.entries);
  const t = getTokens(theme);

  useLayoutEffect(() => {
    const element = dialog.current!;
    element.showModal();
    return () => element.close();
  }, []);

  const changed = Object.keys(entries).some((name) => entries[name] !== result.entries[name]);
  const inputStyle = { background: t.surface, border: "1px solid " + t.border, color: t.text };
  return (
    <dialog
      ref={dialog}
      className="card-review"
      aria-labelledby={title}
      aria-describedby={instructions}
      onCancel={onDismiss}
      onKeyDown={(event) => event.stopPropagation()}
      style={{ background: t.bg, color: t.text, colorScheme: theme }}
    >
      <h2 id={title}>ID card · {filename}</h2>
      <p id={instructions} style={{ color: t.textSecondary }}>
        OCR draft. Check each value against the card before exporting. Saving corrections leaves landmark approval unchanged.
      </p>
      <div className="card-review-body">
        {result.card_image && (
          <img src={result.card_image} alt={"Aligned ID card for " + filename} />
        )}
        <div className="card-review-fields">
          {result.scan.fields.map(({ name, crop_type, status, raw_text }) => {
            const value = entries[name];
            const label = labels[name] ?? name.charAt(0).toUpperCase() + name.slice(1).replace(/_/g, " ");
            const hint = status !== "ok"
              ? "Could not read automatically"
              : raw_text && raw_text !== value ? "Original OCR · " + raw_text : "";
            const hintId = hint ? title + "-" + name : undefined;
            const update = (next: string | boolean | null) => {
              setEntries((previous) => ({ ...previous, [name]: next }));
            };
            return (
              <label key={name}>
                {label}
                {crop_type === "checkbox" ? (
                  <select
                    aria-label={label}
                    aria-describedby={hintId}
                    style={inputStyle}
                    value={value === null ? "" : String(value)}
                    onChange={({ target }) => update(target.value === "" ? null : target.value === "true")}
                  >
                    <option value="">Uncertain</option>
                    <option value="true">Checked</option>
                    <option value="false">Unchecked</option>
                  </select>
                ) : (
                  <input
                    aria-label={label}
                    aria-describedby={hintId}
                    style={inputStyle}
                    value={String(value ?? "")}
                    onChange={({ target }) => update(target.value)}
                    autoComplete="off"
                    spellCheck={false}
                  />
                )}
                {hint && <small id={hintId} style={{ color: t.textSecondary }}>{hint}</small>}
              </label>
            );
          })}
        </div>
      </div>
      <div className="card-review-actions">
        <button type="button" onClick={onDismiss}>{changed ? "Discard changes" : "Close"}</button>
        <button
          type="button"
          disabled={!changed}
          onClick={() => { onResult({ ...result, entries }); onDismiss(); }}
        >
          Save corrections
        </button>
      </div>
    </dialog>
  );
}

// MainView keys this component by upload so switching scans cancels pending reads.
export function CardReader({ filename, theme, result, onResult }: CardReaderProps) {
  const [available, setAvailable] = useState(false);
  const [reading, setReading] = useState(false);
  const [reviewing, setReviewing] = useState(false);
  const [error, setError] = useState("");
  const request = useRef<AbortController | null>(null);
  const t = getTokens(theme);

  useEffect(() => {
    const controller = new AbortController();
    cardReaderAvailable(controller.signal).then((enabled) => {
      if (!controller.signal.aborted) setAvailable(enabled);
    });
    return () => {
      controller.abort();
      request.current?.abort();
    };
  }, []);

  if (!available && !result) return null;

  async function openCard() {
    if (result) {
      setReviewing(true);
      return;
    }
    if (reading) return;
    setError("");
    setReading(true);
    const controller = new AbortController();
    request.current = controller;
    try {
      const next = await readCard(filename, controller.signal);
      if (controller.signal.aborted) return;
      onResult(next);
      setReviewing(true);
    } catch (reason) {
      if (!controller.signal.aborted) {
        setError(reason instanceof Error ? reason.message : "Card reading failed. Please try again.");
      }
    } finally {
      if (!controller.signal.aborted) setReading(false);
    }
  }

  return (
    <div className="card-reader" onKeyDown={(event) => event.stopPropagation()}>
      <button
        type="button"
        onClick={openCard}
        aria-disabled={reading}
        aria-haspopup="dialog"
        style={{ background: t.surface, borderColor: t.border, color: t.textLink }}
      >
        {result ? "Review ID card" : "Read ID card"}
      </button>
      <span role="status" style={{ color: error ? t.error : t.textSecondary }}>
        {error || (reading ? "Reading card…" : result && "Check card values before exporting.")}
      </span>
      {reviewing && result && (
        <CardReviewDialog
          filename={filename}
          theme={theme}
          result={result}
          onResult={onResult}
          onDismiss={() => setReviewing(false)}
        />
      )}
    </div>
  );
}
