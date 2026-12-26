import { getOrCreateSessionId } from "./session";
import type {
  DeleteJobResponse,
  HealthResponse,
  JobListResponse,
  JobResponse,
  MatchRequestOptions,
  MatchResponse,
  RankJobsResponse,
  RankRequestOptions,
} from "./types";

const DEFAULT_TIMEOUT_MS = 30_000;
const LLM_TIMEOUT_MS = 60_000;

export class ApiError extends Error {
  status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function apiFetch<T>(
  path: string,
  init: RequestInit = {},
  timeoutMs: number = DEFAULT_TIMEOUT_MS,
): Promise<T> {
  const headers = new Headers(init.headers);
  headers.set("X-Session-Id", getOrCreateSessionId());

  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), timeoutMs);

  let response: Response;
  try {
    response = await fetch(path, {
      ...init,
      headers,
      signal: controller.signal,
    });
  } catch (err) {
    if (
      typeof err === "object" &&
      err !== null &&
      "name" in err &&
      (err as { name: unknown }).name === "AbortError"
    ) {
      throw new ApiError("Request timed out while waiting for the server. Please try again.", 408);
    }
    throw err;
  } finally {
    clearTimeout(timeoutId);
  }

  if (!response.ok) {
    let message = `Request failed with status ${response.status}.`;
    try {
      const body = (await response.json()) as { detail?: unknown };
      if (typeof body?.detail === "string" && body.detail.trim()) {
        message = body.detail;
      }
    } catch {
      // Response body was not JSON; keep fallback message.
    }
    throw new ApiError(message, response.status);
  }

  return (await response.json()) as T;
}

export function fetchHealth(): Promise<HealthResponse> {
  return apiFetch<HealthResponse>("/api/health", { method: "GET" });
}

export function matchResume(options: MatchRequestOptions): Promise<MatchResponse> {
  const formData = new FormData();
  formData.append("resume", options.resume);
  formData.append("job_description", options.jobDescription);
  formData.append("skill_weight", String(options.skillWeight));
  formData.append("include_suggestions", options.includeSuggestions ? "true" : "false");
  formData.append("llm_consent", options.llmConsent ? "true" : "false");

  return apiFetch<MatchResponse>(
    "/api/match",
    {
      method: "POST",
      body: formData,
    },
    options.includeSuggestions ? LLM_TIMEOUT_MS : DEFAULT_TIMEOUT_MS,
  );
}

export function listJobs(): Promise<JobListResponse> {
  return apiFetch<JobListResponse>("/api/jobs", { method: "GET" });
}

export function createJob(title: string, description: string): Promise<JobResponse> {
  return apiFetch<JobResponse>("/api/jobs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title, description }),
  });
}

export function deleteJob(jobId: string): Promise<DeleteJobResponse> {
  return apiFetch<DeleteJobResponse>(`/api/jobs/${encodeURIComponent(jobId)}`, {
    method: "DELETE",
  });
}

export function rankSavedJobs(options: RankRequestOptions): Promise<RankJobsResponse> {
  const formData = new FormData();
  formData.append("resume", options.resume);
  formData.append("skill_weight", String(options.skillWeight));
  formData.append("include_suggestions", options.includeSuggestions ? "true" : "false");
  formData.append("llm_consent", options.llmConsent ? "true" : "false");

  return apiFetch<RankJobsResponse>(
    "/api/jobs/rank",
    {
      method: "POST",
      body: formData,
    },
    options.includeSuggestions ? LLM_TIMEOUT_MS : DEFAULT_TIMEOUT_MS,
  );
}
