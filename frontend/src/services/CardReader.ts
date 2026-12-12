import { getApiUrl } from "./config";
import { SessionService } from "./SessionService";

interface CardField {
  name: string;
  crop_type: "field" | "checkbox";
  status: string;
  text?: string;
  raw_text?: string;
  checked?: boolean | null;
}

export interface CardResult {
  // Retain the original OCR output separately from corrections made in the editor.
  scan: {
    scan_id: string;
    status: string;
    fields: CardField[];
    values: Record<string, string | number | null> | null;
  };
  card_image?: string;
  entries: Record<string, string | boolean | null>;
}

async function endpoint(): Promise<string> {
  return (await getApiUrl()).replace(/\/+$/, "") + "/read_card";
}

export async function cardReaderAvailable(signal: AbortSignal): Promise<boolean> {
  try {
    const response = await fetch(await endpoint(), {
      headers: SessionService.getSessionHeaders(),
      signal,
    });
    return response.ok && (await response.json()).available === true;
  } catch {
    // Older and offline backends can still use the original specimen ID reader.
    return false;
  }
}

function draftEntries({ fields, values }: CardResult["scan"]): CardResult["entries"] {
  const entries: CardResult["entries"] = {};
  for (const field of fields) {
    if (field.crop_type === "checkbox") {
      entries[field.name] = field.status === "ok" ? field.checked ?? null : null;
    } else {
      // An explicit null means parsing failed. Do not reintroduce the rejected text.
      const value = values?.[field.name] === undefined ? field.text : values[field.name];
      entries[field.name] = field.status === "ok" ? String(value ?? "") : "";
    }
  }
  return entries;
}

export async function readCard(filename: string, signal: AbortSignal): Promise<CardResult> {
  const response = await fetch(await endpoint(), {
    method: "POST",
    headers: { ...SessionService.getSessionHeaders(), "Content-Type": "application/json" },
    body: JSON.stringify({ filename }),
    signal,
  });
  const payload = await response.json().catch(() => null);
  if (!response.ok) {
    throw new Error(payload?.error || "The server could not read this card. Please try again.");
  }
  const scan: CardResult["scan"] = payload?.scan;
  if (scan?.status === "no_card") throw new Error("No ID card was detected in this scan.");
  if (scan?.status === "alignment_failed") {
    throw new Error("The card did not match the template. Check that the whole card is visible.");
  }
  if (scan?.status !== "ok" || !Array.isArray(scan.fields) || !scan.fields.length ||
      scan.scan_id !== filename.replace(/\.[^.]+$/, "")) {
    throw new Error("Could not read fields for this scan. Check the image and try again.");
  }
  return {
    scan,
    card_image: payload.card_image,
    entries: draftEntries(scan),
  };
}
