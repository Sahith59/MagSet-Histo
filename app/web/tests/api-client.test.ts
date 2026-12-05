import { describe, expect, it, vi } from "vitest";
import { createLiveApi } from "@/lib/api/client";
import { ApiError, describeError, errorFromResponse } from "@/lib/api/errors";
import { makeCard, makeResult } from "./fixtures";

function jsonResponse(status: number, body: unknown): Response {
  return new Response(body === undefined ? "" : JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

async function capture(promise: Promise<unknown>): Promise<ApiError> {
  try {
    await promise;
  } catch (error) {
    if (error instanceof ApiError) return error;
    throw error;
  }
  throw new Error("Expected the request to fail");
}

const file = new File([new Uint8Array([1, 2, 3])], "photo.png", { type: "image/png" });
const options = { modelId: "uni2h-conch", method: "gradcam++" as const, explain: true };

describe("live API client error mapping", () => {
  it.each([
    ["unsupported_media", 415],
    ["too_large", 413],
    ["invalid_image", 422],
    ["model_unavailable", 503],
    ["internal", 500],
  ] as const)("maps the contract code %s to a typed error with guidance", async (code, status) => {
    const fetchImpl = vi.fn().mockResolvedValue(jsonResponse(status, { error: { code, message: `server says ${code}` } }));
    const error = await capture(createLiveApi("http://api.test", fetchImpl).predict(file, options));

    expect(error.code).toBe(code);
    expect(error.status).toBe(status);
    const described = describeError(error);
    expect(described.detail).toBe(`server says ${code}`);
    expect(described.title.length).toBeGreaterThan(0);
    expect(described.action.length).toBeGreaterThan(0);
  });

  it("falls back to the HTTP status when the body is not a contract error", () => {
    expect(errorFromResponse(413, { detail: "too big" }).code).toBe("too_large");
    expect(errorFromResponse(415, null).code).toBe("unsupported_media");
    expect(errorFromResponse(503, null).code).toBe("model_unavailable");
    expect(errorFromResponse(502, "oops").code).toBe("internal");
    expect(errorFromResponse(404, null).code).toBe("not_found");
    expect(errorFromResponse(400, null).code).toBe("invalid_request");
    expect(errorFromResponse(418, null).code).toBe("unknown");
  });

  it.each([
    ["invalid_request", 400, "The API rejected the request", /Reload the page/],
    ["not_found", 404, "Not found on the server", /keeps results for 30 minutes/],
  ] as const)("maps the backend's extra code %s to its own title and next step", async (code, status, title, action) => {
    const fetchImpl = vi.fn().mockResolvedValue(jsonResponse(status, { error: { code, message: `server says ${code}` } }));
    const error = await capture(createLiveApi("http://api.test", fetchImpl).result("abc"));

    expect(error.code).toBe(code);
    expect(error.status).toBe(status);
    const described = describeError(error);
    expect(described.title).toBe(title);
    expect(described.action).toMatch(action);
    expect(described.detail).toBe(`server says ${code}`);
  });

  it("keeps the server message for codes outside the contract", () => {
    const error = errorFromResponse(400, { error: { code: "rate_limited", message: "Slow down" } });
    expect(error.code).toBe("unknown");
    expect(describeError(error).detail).toBe("Slow down");
  });

  it("reports a network failure when nothing answers", async () => {
    const fetchImpl = vi.fn().mockRejectedValue(new TypeError("Failed to fetch"));
    const error = await capture(createLiveApi("http://api.test", fetchImpl).health());
    expect(error.code).toBe("network");
    expect(describeError(error).title).toBe("API not reachable");
  });

  it("reports an aborted request as stopped, not as a failure", async () => {
    const fetchImpl = vi.fn().mockRejectedValue(new DOMException("aborted", "AbortError"));
    const error = await capture(createLiveApi("http://api.test", fetchImpl).predict(file, options));
    expect(error.code).toBe("aborted");
  });

  it("rejects a 200 response that does not match the contract", async () => {
    const broken = { ...makeResult(), step1: { label: "maybe", p_malignant: "high" } };
    const fetchImpl = vi.fn().mockResolvedValue(jsonResponse(200, broken));
    const error = await capture(createLiveApi("http://api.test", fetchImpl).predict(file, options));
    expect(error.code).toBe("bad_response");
    expect(error.serverMessage).toContain("step1");
  });
});

describe("live API client success paths", () => {
  it("sends one photo per request with the contract form fields", async () => {
    const fetchImpl = vi.fn().mockResolvedValue(jsonResponse(200, makeResult()));
    const result = await createLiveApi("http://api.test/", fetchImpl).predict(file, options);

    expect(result.final.label).toBe("ductal");
    const [url, init] = fetchImpl.mock.calls[0];
    expect(url).toBe("http://api.test/api/predict");
    const body = init.body as FormData;
    expect(body.getAll("file")).toHaveLength(1);
    expect(body.get("model_id")).toBe("uni2h-conch");
    expect(body.get("method")).toBe("gradcam++");
    expect(body.get("explain")).toBe("true");
  });

  it("accepts model cards as a bare list or inside a models envelope", async () => {
    const card = makeCard();
    const list = createLiveApi("http://api.test", vi.fn().mockResolvedValue(jsonResponse(200, [card])));
    const envelope = createLiveApi("http://api.test", vi.fn().mockResolvedValue(jsonResponse(200, { models: [card] })));
    expect(await list.models()).toEqual([card]);
    expect(await envelope.models()).toEqual([card]);
  });

  it("fetches a stored result by id", async () => {
    const fetchImpl = vi.fn().mockResolvedValue(jsonResponse(200, makeResult()));
    await createLiveApi("http://api.test", fetchImpl).result("abc/def");
    expect(fetchImpl.mock.calls[0][0]).toBe("http://api.test/api/results/abc%2Fdef");
  });
});
