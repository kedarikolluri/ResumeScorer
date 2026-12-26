import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { matchResume } from "./api";
import { SESSION_STORAGE_KEY } from "./session";
import type { HealthResponse, JobResponse, MatchResponse } from "./types";

const SESSION_ID_REGEX = /^[A-Za-z0-9-]{16,64}$/;

const DEFAULT_HEALTH: HealthResponse = {
  status: "ok",
  database_configured: true,
  llm_configured: true,
  llm_provider: "openai",
  max_jobs_per_session: 20,
  max_pdf_bytes: 5 * 1024 * 1024,
  max_resume_chars: 50000,
  max_jd_chars: 30000,
};

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function makePdfFile(name = "resume.pdf", sizeBytes = 1024): File {
  const bytes = new Uint8Array(sizeBytes);
  // Start with %PDF- header bytes
  const header = [0x25, 0x50, 0x44, 0x46, 0x2d];
  header.forEach((b, i) => {
    if (i < bytes.length) bytes[i] = b;
  });
  return new File([bytes], name, { type: "application/pdf" });
}

describe("Resume & Job Matcher App", () => {
  const fetchMock = vi.fn<typeof fetch>();

  beforeEach(() => {
    localStorage.clear();
    fetchMock.mockReset();
    vi.stubGlobal("fetch", fetchMock);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("generates and persists a random session ID in localStorage and sends X-Session-Id header", async () => {
    fetchMock.mockResolvedValueOnce(jsonResponse(DEFAULT_HEALTH));

    render(<App />);

    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        "/api/health",
        expect.objectContaining({ method: "GET" }),
      );
    });

    const storedId = localStorage.getItem(SESSION_STORAGE_KEY);
    expect(storedId).not.toBeNull();
    expect(storedId!).toMatch(SESSION_ID_REGEX);

    const [, init] = fetchMock.mock.calls[0];
    const headers = new Headers(init?.headers);
    expect(headers.get("X-Session-Id")).toBe(storedId);
  });

  it("rejects non-PDF files and oversized >5 MB PDFs without calling /api/match", async () => {
    fetchMock.mockResolvedValueOnce(jsonResponse(DEFAULT_HEALTH));
    const user = userEvent.setup({ applyAccept: false });

    render(<App />);
    const fileInput = screen.getByLabelText(/Resume \(PDF only\)/i);

    const txtFile = new File(["plain text resume"], "notes.txt", { type: "text/plain" });
    await user.upload(fileInput, txtFile);

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Please upload a PDF file (.pdf only).",
    );

    const hugePdf = makePdfFile("huge.pdf", 5 * 1024 * 1024 + 1);
    await user.upload(fileInput, hugePdf);

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "PDF file exceeds the 5 MB limit.",
    );

    await user.type(
      screen.getByRole("textbox", { name: /Job Description/i }),
      "Looking for Python and PostgreSQL experience.",
    );
    await user.click(screen.getByRole("button", { name: /Match Resume/i }));

    const matchCalls = fetchMock.mock.calls.filter(([url]) => url === "/api/match");
    expect(matchCalls).toHaveLength(0);
  });

  it("submits Single Match with unchecked LLM suggestions by default and renders grounded results", async () => {
    const matchPayload: MatchResponse = {
      match_score: 74.5,
      skill_score: 66.7,
      embedding_score: 86.2,
      matched_skills: ["Python", "PostgreSQL"],
      missing_skills: ["Kubernetes"],
      supporting_lines: {
        Python: ["Built FastAPI services in Python for internal analytics."],
        PostgreSQL: ["Designed PostgreSQL schemas and tuned slow queries."],
      },
      suggestions: null,
      missing_skill_guidance: null,
      suggestions_provider: null,
      discarded_suggestions_count: 0,
    };

    fetchMock.mockImplementation(async (input) => {
      if (input === "/api/health") return jsonResponse(DEFAULT_HEALTH);
      if (input === "/api/match") return jsonResponse(matchPayload);
      throw new Error(`Unexpected fetch: ${String(input)}`);
    });

    const user = userEvent.setup();
    render(<App />);

    const checkbox = screen.getByRole("checkbox", {
      name: /Include grounded suggestions from external LLM/i,
    });
    expect(checkbox).not.toBeChecked();

    await user.upload(screen.getByLabelText(/Resume \(PDF only\)/i), makePdfFile());
    await user.type(
      screen.getByRole("textbox", { name: /Job Description/i }),
      "Seeking engineer with Python, PostgreSQL, and Kubernetes.",
    );
    await user.click(screen.getByRole("button", { name: /Match Resume/i }));

    await waitFor(() => {
      expect(screen.getByRole("progressbar", { name: /Match Score/i })).toHaveAttribute(
        "aria-valuenow",
        "75",
      );
    });

    const matchCall = fetchMock.mock.calls.find(([url]) => url === "/api/match");
    expect(matchCall).toBeDefined();
    const formData = matchCall![1]?.body as FormData;
    expect(formData.get("include_suggestions")).toBe("false");
    expect(formData.get("llm_consent")).toBe("false");
    expect(formData.get("skill_weight")).toBe("0.6");
    expect(formData.get("job_description")).toBe(
      "Seeking engineer with Python, PostgreSQL, and Kubernetes.",
    );

    const headers = new Headers(matchCall![1]?.headers);
    expect(headers.get("X-Session-Id")).toMatch(SESSION_ID_REGEX);

    expect(screen.getAllByText("74.5").length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText("66.7")).toBeInTheDocument();
    expect(screen.getByText("86.2")).toBeInTheDocument();

    const matchedSection = screen.getByRole("region", { name: /Matched Skills/i });
    expect(within(matchedSection).getByText("Python")).toBeInTheDocument();
    expect(within(matchedSection).getByText("PostgreSQL")).toBeInTheDocument();
    expect(
      within(matchedSection).getByText("Built FastAPI services in Python for internal analytics."),
    ).toBeInTheDocument();
    expect(
      within(matchedSection).getByText("Designed PostgreSQL schemas and tuned slow queries."),
    ).toBeInTheDocument();

    const missingSection = screen.getByRole("region", { name: /Missing Skills/i });
    expect(within(missingSection).getByText("Kubernetes")).toBeInTheDocument();
  });

  it("shows LLM privacy notice and sends consent when checked, rendering cited suggestions and guidance", async () => {
    const matchWithSuggestions: MatchResponse = {
      match_score: 68.0,
      skill_score: 50.0,
      embedding_score: 95.0,
      matched_skills: ["Python"],
      missing_skills: ["Docker"],
      supporting_lines: {
        Python: ["Developed Python ETL scripts processing 10k rows daily."],
      },
      suggestions: [
        {
          suggestion: "Move your ETL pipeline bullet higher to highlight Python data work.",
          cited_line: "Developed Python ETL scripts processing 10k rows daily.",
        },
      ],
      missing_skill_guidance: [
        {
          skill: "Docker",
          message: "Docker: add this only if you have used it.",
        },
      ],
      suggestions_provider: "openai",
      discarded_suggestions_count: 1,
    };

    fetchMock.mockImplementation(async (input) => {
      if (input === "/api/health") return jsonResponse(DEFAULT_HEALTH);
      if (input === "/api/match") return jsonResponse(matchWithSuggestions);
      throw new Error(`Unexpected fetch: ${String(input)}`);
    });

    const user = userEvent.setup();
    render(<App />);

    expect(
      screen.getByText(/sends your resume text \(with emails, phone numbers, and links removed\)/i),
    ).toBeInTheDocument();
    expect(screen.getByText(/NVIDIA/i)).toBeInTheDocument();
    expect(screen.getByText(/Groq/i)).toBeInTheDocument();
    expect(screen.getByText(/Your resume is never stored/i)).toBeInTheDocument();

    const checkbox = screen.getByRole("checkbox", {
      name: /Include grounded suggestions from external LLM/i,
    });
    await user.click(checkbox);
    expect(checkbox).toBeChecked();

    await user.upload(screen.getByLabelText(/Resume \(PDF only\)/i), makePdfFile());
    await user.type(screen.getByRole("textbox", { name: /Job Description/i }), "Need Python and Docker.");
    await user.click(screen.getByRole("button", { name: /Match Resume/i }));

    await waitFor(() => {
      expect(
        screen.getByText(/Move your ETL pipeline bullet higher/i),
      ).toBeInTheDocument();
    });

    const matchCall = fetchMock.mock.calls.find(([url]) => url === "/api/match");
    const formData = matchCall![1]?.body as FormData;
    expect(formData.get("include_suggestions")).toBe("true");
    expect(formData.get("llm_consent")).toBe("true");

    const suggestionsSection = screen.getByRole("region", {
      name: /Suggestions \(Grounded in Resume\)/i,
    });
    expect(
      within(suggestionsSection).getByText(
        "Developed Python ETL scripts processing 10k rows daily.",
      ),
    ).toBeInTheDocument();
    expect(within(suggestionsSection).getByText(/1 suggestion was discarded/i)).toBeInTheDocument();

    const guidanceSection = screen.getByRole("region", {
      name: /Missing Skill Guidance/i,
    });
    expect(
      within(guidanceSection).getByText("Docker: add this only if you have used it."),
    ).toBeInTheDocument();
  });

  it("supports saving, listing with cap, deleting, and ranking jobs in score order", async () => {
    const initialJob: JobResponse = {
      id: "job-1",
      title: "Frontend Engineer",
      description: "React and TypeScript UI development.",
      chunk_count: 1,
      created_at: "2026-12-26T00:00:00Z",
    };

    const createdJob: JobResponse = {
      id: "job-2",
      title: "Backend Python Engineer",
      description: "FastAPI, Python, PostgreSQL backend APIs.",
      chunk_count: 2,
      created_at: "2026-12-26T01:00:00Z",
    };

    let savedJobs: JobResponse[] = [initialJob];

    fetchMock.mockImplementation(async (input, init) => {
      const url = String(input);
      if (url === "/api/health") return jsonResponse(DEFAULT_HEALTH);
      if (url === "/api/jobs" && (!init?.method || init.method === "GET")) {
        return jsonResponse({
          jobs: savedJobs,
          count: savedJobs.length,
          max_jobs_per_session: 20,
        });
      }
      if (url === "/api/jobs" && init?.method === "POST") {
        savedJobs = [createdJob, ...savedJobs];
        return jsonResponse(createdJob, 201);
      }
      if (url === "/api/jobs/job-1" && init?.method === "DELETE") {
        savedJobs = savedJobs.filter((j) => j.id !== "job-1");
        return jsonResponse({ deleted: true, id: "job-1" });
      }
      if (url === "/api/jobs/rank" && init?.method === "POST") {
        return jsonResponse({
          total_jobs_ranked: 2,
          results: [
            {
              job: initialJob,
              match: {
                match_score: 48.0,
                skill_score: 40.0,
                embedding_score: 60.0,
                matched_skills: ["TypeScript"],
                missing_skills: ["React"],
                supporting_lines: { TypeScript: ["Typed API client in TypeScript."] },
                suggestions: null,
                missing_skill_guidance: null,
                suggestions_provider: null,
                discarded_suggestions_count: 0,
              },
            },
            {
              job: createdJob,
              match: {
                match_score: 91.0,
                skill_score: 100.0,
                embedding_score: 77.5,
                matched_skills: ["Python", "PostgreSQL"],
                missing_skills: [],
                supporting_lines: {
                  Python: ["Led Python API rewrite."],
                  PostgreSQL: ["Operated PostgreSQL clusters."],
                },
                suggestions: null,
                missing_skill_guidance: null,
                suggestions_provider: null,
                discarded_suggestions_count: 0,
              },
            },
          ],
        });
      }
      throw new Error(`Unexpected fetch: ${url} (${init?.method ?? "GET"})`);
    });

    const user = userEvent.setup();
    render(<App />);

    await user.click(screen.getByRole("button", { name: /Saved Jobs & Rank/i }));

    expect(await screen.findByText("Frontend Engineer")).toBeInTheDocument();
    expect(screen.getByText("1 / 20 saved")).toBeInTheDocument();

    // Save a new job
    await user.type(screen.getByLabelText(/Job Title/i), "Backend Python Engineer");
    await user.type(
      screen.getByRole("textbox", { name: /Job Description/i }),
      "FastAPI, Python, PostgreSQL backend APIs.",
    );
    await user.click(screen.getByRole("button", { name: /Save Job/i }));

    expect(await screen.findByText("Backend Python Engineer")).toBeInTheDocument();
    expect(screen.getByText("2 / 20 saved")).toBeInTheDocument();
    expect(screen.getByText("2 chunks")).toBeInTheDocument();

    // Rank saved jobs (intentionally returned unsorted from mock to verify score sorting)
    await user.upload(screen.getByLabelText(/Resume for Ranking/i), makePdfFile());
    await user.click(screen.getByRole("button", { name: /Rank Saved Jobs/i }));

    const rankedSection = await screen.findByRole("region", { name: /Ranked Job Results/i });
    const cards = within(rankedSection).getAllByRole("article");
    expect(cards).toHaveLength(2);
    expect(cards[0]).toHaveAttribute("aria-label", "Rank #1: Backend Python Engineer");
    expect(within(cards[0]).getByText("#1")).toBeInTheDocument();
    expect(within(cards[0]).getAllByText("91").length).toBeGreaterThanOrEqual(1);
    expect(cards[1]).toHaveAttribute("aria-label", "Rank #2: Frontend Engineer");
    expect(within(cards[1]).getByText("#2")).toBeInTheDocument();
    expect(within(cards[1]).getAllByText("48").length).toBeGreaterThanOrEqual(1);

    // Delete a job
    await user.click(screen.getByRole("button", { name: /Delete Frontend Engineer/i }));
    await waitFor(() => {
      expect(screen.queryByRole("button", { name: /Delete Frontend Engineer/i })).not.toBeInTheDocument();
    });
    expect(screen.getByText("1 / 20 saved")).toBeInTheDocument();
  });

  it("displays clear error banner when backend returns HTTP 429 or 400 detail", async () => {
    let callCount = 0;
    fetchMock.mockImplementation(async (input) => {
      if (input === "/api/health") return jsonResponse(DEFAULT_HEALTH);
      if (input === "/api/match") {
        callCount += 1;
        if (callCount === 1) {
          return jsonResponse({ detail: "Rate limit exceeded. Please wait before retrying." }, 429);
        }
        return jsonResponse({ detail: "Resume PDF contains no readable text." }, 400);
      }
      throw new Error(`Unexpected fetch: ${String(input)}`);
    });

    const user = userEvent.setup();
    render(<App />);

    await user.upload(screen.getByLabelText(/Resume \(PDF only\)/i), makePdfFile());
    await user.type(screen.getByRole("textbox", { name: /Job Description/i }), "Python engineer role.");
    await user.click(screen.getByRole("button", { name: /Match Resume/i }));

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Rate limit exceeded. Please wait before retrying.",
    );

    await user.click(screen.getByRole("button", { name: /Match Resume/i }));

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Resume PDF contains no readable text.",
    );
  });

  it("shows suggestions_notice status while keeping full match results and guidance visible", async () => {
    const noticeText = "AI suggestions are temporarily unavailable; showing your match results above.";
    const matchWithNotice: MatchResponse = {
      match_score: 72.0,
      skill_score: 60.0,
      embedding_score: 90.0,
      matched_skills: ["Python"],
      missing_skills: ["Kubernetes"],
      supporting_lines: {
        Python: ["Built FastAPI services in Python for customer analytics."],
      },
      suggestions: null,
      suggestions_notice: noticeText,
      missing_skill_guidance: [
        {
          skill: "Kubernetes",
          message: "Kubernetes: add this only if you have used it.",
        },
      ],
      suggestions_provider: null,
      discarded_suggestions_count: 0,
    };

    fetchMock.mockImplementation(async (input) => {
      if (input === "/api/health") return jsonResponse(DEFAULT_HEALTH);
      if (input === "/api/match") return jsonResponse(matchWithNotice, 200);
      throw new Error(`Unexpected fetch: ${String(input)}`);
    });

    const user = userEvent.setup();
    render(<App />);

    await user.click(
      screen.getByRole("checkbox", {
        name: /Include grounded suggestions from external LLM/i,
      }),
    );
    await user.upload(screen.getByLabelText(/Resume \(PDF only\)/i), makePdfFile());
    await user.type(
      screen.getByRole("textbox", { name: /Job Description/i }),
      "Need Python and Kubernetes.",
    );
    await user.click(screen.getByRole("button", { name: /Match Resume/i }));

    expect(await screen.findByRole("status")).toHaveTextContent(noticeText);

    expect(screen.getByRole("progressbar", { name: /Match Score/i })).toHaveAttribute(
      "aria-valuenow",
      "72",
    );
    expect(screen.getAllByText("72").length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText("60")).toBeInTheDocument();
    expect(screen.getByText("90")).toBeInTheDocument();

    const matchedSection = screen.getByRole("region", { name: /Matched Skills/i });
    expect(within(matchedSection).getByText("Python")).toBeInTheDocument();
    expect(
      within(matchedSection).getByText("Built FastAPI services in Python for customer analytics."),
    ).toBeInTheDocument();

    const missingSection = screen.getByRole("region", { name: /Missing Skills/i });
    expect(within(missingSection).getByText("Kubernetes")).toBeInTheDocument();

    const guidanceSection = screen.getByRole("region", { name: /Missing Skill Guidance/i });
    expect(
      within(guidanceSection).getByText("Kubernetes: add this only if you have used it."),
    ).toBeInTheDocument();
  });

  it("passes an AbortSignal in matchResume when includeSuggestions is true", async () => {
    const matchPayload: MatchResponse = {
      match_score: 50.0,
      skill_score: 50.0,
      embedding_score: 50.0,
      matched_skills: [],
      missing_skills: [],
      supporting_lines: {},
      suggestions: null,
      missing_skill_guidance: null,
      suggestions_provider: null,
      discarded_suggestions_count: 0,
    };

    fetchMock.mockResolvedValueOnce(jsonResponse(matchPayload));

    await matchResume({
      resume: makePdfFile(),
      jobDescription: "Python developer",
      skillWeight: 0.6,
      includeSuggestions: true,
      llmConsent: true,
    });

    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [, init] = fetchMock.mock.calls[0];
    expect(init?.signal).toBeInstanceOf(AbortSignal);
  });
});
