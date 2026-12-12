import { afterEach, describe, expect, it, vi } from "vitest";
import { cardReaderAvailable, readCard } from "./CardReader";

vi.mock("./SessionService", () => ({
  SessionService: { getSessionHeaders: () => ({ "X-Session-ID": "test-session" }) },
}));
vi.mock("./config", () => ({ getApiUrl: async () => "/api/" }));

const { signal } = new AbortController();

afterEach(() => vi.unstubAllGlobals());

describe("ID card reader", () => {
  it("only offers reading when explicitly enabled", async () => {
    const fetch = vi.fn()
      .mockResolvedValueOnce(Response.json({ available: true }))
      .mockResolvedValueOnce(Response.json({ available: false }))
      .mockResolvedValueOnce(new Response("Not found", { status: 404 }))
      .mockRejectedValueOnce(new Error("offline"));
    vi.stubGlobal("fetch", fetch);

    expect(await cardReaderAvailable(signal)).toBe(true);
    expect(fetch).toHaveBeenCalledWith("/api/read_card", {
      headers: { "X-Session-ID": "test-session" }, signal,
    });
    expect(await cardReaderAvailable(signal)).toBe(false);
    expect(await cardReaderAvailable(signal)).toBe(false);
    expect(await cardReaderAvailable(signal)).toBe(false);
  });

  it("keeps raw OCR separate from editable values and preserves uncertain checkboxes", async () => {
    const scan = {
      scan_id: "LIZ.002",
      status: "ok",
      fields: [
        { name: "day", crop_type: "field", status: "ok", raw_text: "32", text: "32" },
        { name: "year", crop_type: "field", status: "ok", text: "00" },
        { name: "id", crop_type: "field", status: "ok", text: "012" },
        { name: "mass", crop_type: "field", status: "error" },
        { name: "caro", crop_type: "checkbox", status: "ok", checked: null },
        { name: "cris", crop_type: "checkbox", status: "ok", checked: false },
        { name: "cb_f", crop_type: "checkbox", status: "ok", checked: true },
        { name: "cb_j", crop_type: "checkbox", status: "deferred" },
      ],
      values: { day: null, year: 0, date: null },
    };
    const card_image = "data:image/png;base64,AQ==";
    const fetch = vi.fn().mockResolvedValue(Response.json({ scan, card_image }));
    vi.stubGlobal("fetch", fetch);
    const result = await readCard("LIZ.002.jpg", signal);
    expect(fetch).toHaveBeenCalledWith("/api/read_card", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Session-ID": "test-session" },
      body: JSON.stringify({ filename: "LIZ.002.jpg" }),
      signal,
    });
    expect(result).toEqual({
      scan, card_image,
      entries: { day: "", year: "0", id: "012", mass: "", caro: null, cris: false, cb_f: true, cb_j: null },
    });
    result.entries.day = "12";
    expect(result.scan).toEqual(scan);
  });

  it.each([
    ["no_card", "No ID card"],
    ["alignment_failed", "template"],
    ["unreadable_scan", "Could not read"],
    ["ok", "Could not read"],
  ])("does not attach a failed or mismatched %s scan", async (status, message) => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(
      Response.json({ scan: { status, scan_id: "other", fields: [{ name: "day" }] } })
    ));
    await expect(readCard("abc.jpg", signal)).rejects.toThrow(message);
  });

  it("reports retry guidance when the backend is busy", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(
      Response.json({ error: "Try again shortly." }, { status: 429 })
    ));
    await expect(readCard("abc.jpg", signal)).rejects.toThrow("Try again shortly.");
  });
});
