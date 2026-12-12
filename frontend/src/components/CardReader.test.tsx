import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import type { CardResult } from "../services/CardReader";
import { CardReader, CardReviewDialog } from "./CardReader";

const result: CardResult = {
  card_image: "data:image/png;base64,AQ==",
  scan: {
    scan_id: "LIZ.001", status: "ok", values: null,
    fields: [
      { name: "id", crop_type: "field", status: "ok", raw_text: "AB" },
      { name: "mass", crop_type: "field", status: "error" },
      { name: "cb_m", crop_type: "checkbox", status: "ok", checked: null },
    ],
  },
  entries: { id: "AB1", mass: "", cb_m: null },
};

describe("Card reader controls", () => {
  it("hides the control until availability is known and keeps a saved scan accessible", () => {
    const props = { filename: "LIZ.001.jpg", theme: "dark" as const, onResult: vi.fn() };
    expect(renderToStaticMarkup(<CardReader {...props} />)).toBe("");
    expect(renderToStaticMarkup(<CardReader {...props} result={result} />)).toContain("Review ID card");
    expect(props.onResult).not.toHaveBeenCalled();
  });

  it("shows the aligned scan, current entries, original OCR and fields requiring manual review", () => {
    const html = renderToStaticMarkup(
      <CardReviewDialog
        filename="LIZ.001.jpg" theme="light" result={result} onResult={vi.fn()} onDismiss={vi.fn()}
      />
    );
    expect(html).toContain("<dialog");
    expect(html).toContain("OCR draft");
    expect(html).toContain("Aligned ID card for LIZ.001.jpg");
    expect(html).toContain("Recapture ID");
    expect(html).toContain('value="AB1"');
    expect(html).toContain("Original OCR · AB");
    expect(html).toContain("Could not read automatically");
    expect(html).toContain('<option value="" selected="">Uncertain</option>');
    expect(html).toContain("Save corrections");
  });
});
