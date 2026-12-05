import type { z } from "zod";
import { ApiError, errorFromResponse } from "./errors";
import {
  HealthSchema,
  ModelCardsSchema,
  PredictResultSchema,
  type Health,
  type ModelCard,
  type PredictResult,
} from "./schemas";
import type { PredictOptions, WorkbenchApi } from "./types";

type FetchLike = (input: string, init?: RequestInit) => Promise<Response>;

function isAbort(error: unknown): boolean {
  return error instanceof DOMException && error.name === "AbortError";
}

function summariseIssues(error: z.ZodError): string {
  const first = error.issues.slice(0, 3).map((issue) => {
    const path = issue.path.join(".") || "(root)";
    return `${path}: ${issue.message}`;
  });
  return `Response did not match the contract (${first.join("; ")}).`;
}

async function readJson(response: Response): Promise<unknown> {
  const text = await response.text();
  if (!text) return null;
  try {
    return JSON.parse(text);
  } catch {
    return null;
  }
}

export function createLiveApi(baseUrl: string, fetchImpl?: FetchLike): WorkbenchApi {
  const doFetch: FetchLike = fetchImpl ?? ((input, init) => fetch(input, init));
  const root = baseUrl.replace(/\/+$/, "");

  async function request<T>(path: string, schema: z.ZodType<T>, init?: RequestInit): Promise<T> {
    let response: Response;
    try {
      response = await doFetch(`${root}${path}`, { ...init, headers: { Accept: "application/json" } });
    } catch (error) {
      if (isAbort(error)) throw new ApiError("aborted");
      throw new ApiError("network", { serverMessage: `No response from ${root}.` });
    }

    const body = await readJson(response);
    if (!response.ok) throw errorFromResponse(response.status, body);

    const parsed = schema.safeParse(body);
    if (!parsed.success) {
      throw new ApiError("bad_response", {
        status: response.status,
        serverMessage: summariseIssues(parsed.error),
      });
    }
    return parsed.data;
  }

  return {
    mode: "live",
    baseUrl: root,
    health: (signal): Promise<Health> => request("/api/health", HealthSchema, { signal }),
    models: (signal): Promise<ModelCard[]> => request("/api/models", ModelCardsSchema, { signal }),
    result: (id, signal): Promise<PredictResult> =>
      request(`/api/results/${encodeURIComponent(id)}`, PredictResultSchema, { signal }),
    predict(file: File, options: PredictOptions, signal?: AbortSignal): Promise<PredictResult> {
      const form = new FormData();
      form.append("file", file, file.name);
      form.append("model_id", options.modelId);
      form.append("explain", options.explain ? "true" : "false");
      form.append("method", options.method);
      return request("/api/predict", PredictResultSchema, { method: "POST", body: form, signal });
    },
  };
}
