import { createLiveApi } from "./client";
import { createMockApi } from "./mock";
import type { ApiMode, WorkbenchApi } from "./types";

export const ENV_MODE: ApiMode = process.env.NEXT_PUBLIC_API_MODE === "mock" ? "mock" : "live";
export const API_BASE = (process.env.NEXT_PUBLIC_API_BASE || "http://127.0.0.1:8000").replace(/\/+$/, "");

const instances: Partial<Record<ApiMode, WorkbenchApi>> = {};

export function getApi(mode: ApiMode): WorkbenchApi {
  const existing = instances[mode];
  if (existing) return existing;
  const created = mode === "mock" ? createMockApi() : createLiveApi(API_BASE);
  instances[mode] = created;
  return created;
}

export * from "./types";
export * from "./schemas";
export * from "./errors";
