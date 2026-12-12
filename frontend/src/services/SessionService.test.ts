import { describe, expect, it, vi } from "vitest";

describe("session persistence without a browser runtime", () => {
  it("loads and reports no cached session instead of throwing", async () => {
    const { SessionService } = await import("./SessionService");

    expect(SessionService.getStorageType()).toBe("localStorage");
    expect(SessionService.getSessionId()).toBeNull();
    expect(SessionService.hasActiveSession()).toBe(false);
    expect(SessionService.isCachedSessionFresh()).toBe(false);
  });

  it("clears a session without touching absent storage", async () => {
    const { SessionService } = await import("./SessionService");

    expect(() => SessionService.clearSession()).not.toThrow();
    expect(SessionService.getSessionId()).toBeNull();
  });

  it("exposes session headers with no stored id", async () => {
    const { SessionService } = await import("./SessionService");

    expect(SessionService.getSessionHeaders()).not.toHaveProperty("X-Session-ID");
  });
});

it("shares one session when editor startup runs concurrently", async () => {
  const { SessionService } = await import("./SessionService");
  const start = vi.spyOn(SessionService, "startNewSession").mockResolvedValue("one");
  try {
    await Promise.all([SessionService.initializeSession(), SessionService.initializeSession()]);
    expect(start).toHaveBeenCalledTimes(1);
  } finally {
    start.mockRestore();
  }
});
