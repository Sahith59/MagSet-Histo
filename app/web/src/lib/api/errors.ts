import { ApiErrorBodySchema } from "./schemas";

export const CONTRACT_ERROR_CODES = [
  "unsupported_media",
  "too_large",
  "invalid_image",
  "model_unavailable",
  "internal",
] as const;

/** Codes the backend sends that the CONTRACT does not list (documented in app/api/README.md). */
export const EXTRA_SERVER_ERROR_CODES = ["invalid_request", "not_found"] as const;

const SERVER_ERROR_CODES = [...CONTRACT_ERROR_CODES, ...EXTRA_SERVER_ERROR_CODES] as const;

export type ContractErrorCode = (typeof CONTRACT_ERROR_CODES)[number];
export type ServerErrorCode = (typeof SERVER_ERROR_CODES)[number];
export type ClientErrorCode = "network" | "bad_response" | "aborted" | "unknown";
export type ApiErrorCode = ServerErrorCode | ClientErrorCode;

interface ErrorCopy {
  title: string;
  action: string;
}

export const ERROR_COPY: Record<ApiErrorCode, ErrorCopy> = {
  unsupported_media: {
    title: "File type not supported",
    action: "Use a PNG, JPEG or TIFF photo.",
  },
  too_large: {
    title: "Photo is too large",
    action: "The limit is 20 MB and 40 megapixels. Export a smaller copy and add it again.",
  },
  invalid_image: {
    title: "Photo could not be read",
    action: "The file did not decode as an image. Check that it opens in an image viewer.",
  },
  model_unavailable: {
    title: "Model not available",
    action: "The selected model is not loaded on the server. Choose the other model or wait for it to finish loading.",
  },
  internal: {
    title: "The server failed on this photo",
    action: "Try the photo again. If it fails twice, check the API log.",
  },
  invalid_request: {
    title: "The API rejected the request",
    action:
      "A setting or the upload form was not accepted. Reload the page so the app and API agree, then queue the photo again.",
  },
  not_found: {
    title: "Not found on the server",
    action:
      "The API keeps results for 30 minutes and forgets them when it restarts. Analyze the photo again for the full result.",
  },
  network: {
    title: "API not reachable",
    action: "Start the backend, then retry. The page reconnects on its own.",
  },
  bad_response: {
    title: "Unexpected response from the API",
    action: "The API replied in a shape this app does not recognise. The app and API versions may not match.",
  },
  aborted: {
    title: "Stopped",
    action: "The request was cancelled before a result came back.",
  },
  unknown: {
    title: "Request failed",
    action: "Try again. If it repeats, check the API log.",
  },
};

export class ApiError extends Error {
  readonly code: ApiErrorCode;
  readonly status: number | null;
  readonly serverMessage: string | null;

  constructor(code: ApiErrorCode, options: { status?: number | null; serverMessage?: string | null } = {}) {
    super(options.serverMessage ?? ERROR_COPY[code].title);
    this.name = "ApiError";
    this.code = code;
    this.status = options.status ?? null;
    this.serverMessage = options.serverMessage ?? null;
  }
}

export interface DescribedError {
  code: ApiErrorCode;
  title: string;
  action: string;
  detail: string | null;
  status: number | null;
}

function isServerCode(code: string): code is ServerErrorCode {
  return (SERVER_ERROR_CODES as readonly string[]).includes(code);
}

function codeFromStatus(status: number): ApiErrorCode {
  if (status === 400) return "invalid_request";
  if (status === 404) return "not_found";
  if (status === 413) return "too_large";
  if (status === 415) return "unsupported_media";
  if (status === 503) return "model_unavailable";
  if (status >= 500) return "internal";
  return "unknown";
}

export function errorFromResponse(status: number, body: unknown): ApiError {
  const parsed = ApiErrorBodySchema.safeParse(body);
  if (parsed.success) {
    const { code, message } = parsed.data.error;
    return new ApiError(isServerCode(code) ? code : "unknown", {
      status,
      serverMessage: message,
    });
  }
  return new ApiError(codeFromStatus(status), {
    status,
    serverMessage: `HTTP ${status} without a contract error body.`,
  });
}

export function describeError(error: unknown): DescribedError {
  if (error instanceof ApiError) {
    const copy = ERROR_COPY[error.code];
    return {
      code: error.code,
      title: copy.title,
      action: copy.action,
      detail: error.serverMessage,
      status: error.status,
    };
  }
  const message = error instanceof Error ? error.message : String(error);
  return { ...ERROR_COPY.unknown, code: "unknown", detail: message, status: null };
}
