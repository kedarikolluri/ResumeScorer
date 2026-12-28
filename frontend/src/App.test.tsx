import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { matchResume } from "./api";
import { ResultView } from "./components/ResultView";
import { SCORE_RING_CIRCUMFERENCE, getMatchHeadline } from "./components/ScoreRing";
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
    const fileInput = screen.getByLabelText(/Resume PDF/i);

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
    await user.click(screen.getByRole("button", { name: /Check my match/i }));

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
      name: /Give me AI tips/i,
    });
    expect(checkbox).not.toBeChecked();

    await user.upload(screen.getByLabelText(/Resume PDF/i), makePdfFile());
    await user.type(
      screen.getByRole("textbox", { name: /Job Description/i }),
      "Seeking engineer with Python, PostgreSQL, and Kubernetes.",
    );
    await user.click(screen.getByRole("button", { name: /Check my match/i }));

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

  it("shows LLM privacy notice and sends consent when checked, rendering cited suggestions and single missing-skills note", async () => {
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
      screen.getByText(/If ticked, your resume text \(emails, phones and links removed\)/i),
    ).toBeInTheDocument();
    expect(screen.getByText(/NVIDIA/i)).toBeInTheDocument();
    expect(screen.getByText(/Groq/i)).toBeInTheDocument();
    expect(screen.getByText(/is never stored/i)).toBeInTheDocument();

    const checkbox = screen.getByRole("checkbox", {
      name: /Give me AI tips/i,
    });
    await user.click(checkbox);
    expect(checkbox).toBeChecked();

    await user.upload(screen.getByLabelText(/Resume PDF/i), makePdfFile());
    await user.type(screen.getByRole("textbox", { name: /Job Description/i }), "Need Python and Docker.");
    await user.click(screen.getByRole("button", { name: /Check my match/i }));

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
      name: /Friendly tips/i,
    });
    expect(
      within(suggestionsSection).getByText(
        /Developed Python ETL scripts processing 10k rows daily\./i,
      ),
    ).toBeInTheDocument();
    expect(within(suggestionsSection).getByText(/1 suggestion was discarded/i)).toBeInTheDocument();

    const missingSection = screen.getByRole("region", { name: /Missing Skills/i });
    expect(within(missingSection).getByText("Docker")).toBeInTheDocument();
    expect(
      within(missingSection).getAllByText("Add these only if you have used them."),
    ).toHaveLength(1);
    expect(
      screen.queryByRole("region", { name: /Missing Skill Guidance/i }),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByText("Docker: add this only if you have used it."),
    ).not.toBeInTheDocument();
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
                missing_skill_guidance: [
                  { skill: "AWS", message: "AWS: add this only if you have used it." },
                  { skill: "Docker", message: "Docker: add this only if you have used it." },
                ],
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
                missing_skill_guidance: [
                  { skill: "AWS", message: "AWS: add this only if you have used it." },
                  { skill: "Docker", message: "Docker: add this only if you have used it." },
                ],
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

    await user.click(screen.getByRole("button", { name: /Saved jobs/i }));

    expect(await screen.findByText("Frontend Engineer")).toBeInTheDocument();
    expect(screen.getByText("1 / 20 saved")).toBeInTheDocument();

    // Save a new job
    await user.type(screen.getByLabelText(/Job Title/i), "Backend Python Engineer");
    await user.type(
      screen.getByRole("textbox", { name: /Job Description/i }),
      "FastAPI, Python, PostgreSQL backend APIs.",
    );
    await user.click(screen.getByRole("button", { name: /Save job/i }));

    expect(await screen.findByText("Backend Python Engineer")).toBeInTheDocument();
    expect(screen.getByText("2 / 20 saved")).toBeInTheDocument();
    expect(screen.getByText("2 chunks")).toBeInTheDocument();

    // Rank saved jobs (intentionally returned unsorted from mock to verify score sorting)
    await user.upload(screen.getByLabelText(/Resume PDF for ranking/i), makePdfFile());
    await user.click(screen.getByRole("button", { name: /Rank my jobs/i }));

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

    await user.upload(screen.getByLabelText(/Resume PDF/i), makePdfFile());
    await user.type(screen.getByRole("textbox", { name: /Job Description/i }), "Python engineer role.");
    await user.click(screen.getByRole("button", { name: /Check my match/i }));

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Rate limit exceeded. Please wait before retrying.",
    );

    await user.click(screen.getByRole("button", { name: /Check my match/i }));

    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Resume PDF contains no readable text.",
    );
  });

  it("shows suggestions_notice status while keeping full match results and single missing-skills note visible", async () => {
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
        name: /Give me AI tips/i,
      }),
    );
    await user.upload(screen.getByLabelText(/Resume PDF/i), makePdfFile());
    await user.type(
      screen.getByRole("textbox", { name: /Job Description/i }),
      "Need Python and Kubernetes.",
    );
    await user.click(screen.getByRole("button", { name: /Check my match/i }));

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
    expect(
      within(missingSection).getAllByText("Add these only if you have used them."),
    ).toHaveLength(1);
    expect(
      screen.queryByRole("region", { name: /Missing Skill Guidance/i }),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByText("Kubernetes: add this only if you have used it."),
    ).not.toBeInTheDocument();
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

  it("returns to matching with preserved inputs and resubmits without re-choosing the PDF", async () => {
    const matchPayload: MatchResponse = {
      match_score: 82.0,
      skill_score: 80.0,
      embedding_score: 85.0,
      matched_skills: ["Python"],
      missing_skills: ["Go"],
      supporting_lines: {
        Python: ["Built Python services."],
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

    const jdText = "Backend role with Python and Go.";
    await user.upload(screen.getByLabelText(/Resume PDF/i), makePdfFile("resume.pdf"));
    await user.type(screen.getByRole("textbox", { name: /Job Description/i }), jdText);
    const slider = screen.getByRole("slider", { name: /Skill weight/i });
    fireEvent.change(slider, { target: { value: "75" } });
    await user.click(screen.getByRole("checkbox", { name: /Give me AI tips/i }));

    await user.click(screen.getByRole("button", { name: /Check my match/i }));

    expect(await screen.findByRole("button", { name: /Back to matching/i })).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Check my match/i })).not.toBeInTheDocument();
    expect(screen.queryByText(/Sample result/i)).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /Back to matching/i }));

    expect(screen.getByText("resume.pdf")).toBeInTheDocument();
    expect(screen.getByRole("textbox", { name: /Job Description/i })).toHaveValue(jdText);
    expect(screen.getByRole("slider", { name: /Skill weight/i })).toHaveValue("75");
    expect(screen.getByRole("checkbox", { name: /Give me AI tips/i })).toBeChecked();

    await user.click(screen.getByRole("button", { name: /Check my match/i }));

    await waitFor(() => {
      const matchCalls = fetchMock.mock.calls.filter(([url]) => url === "/api/match");
      expect(matchCalls).toHaveLength(2);
    });

    const matchCalls = fetchMock.mock.calls.filter(([url]) => url === "/api/match");
    const secondFormData = matchCalls[1][1]?.body as FormData;
    const uploadedFile = secondFormData.get("resume");
    expect(uploadedFile).toBeInstanceOf(File);
    expect((uploadedFile as File).name).toBe("resume.pdf");
    expect(secondFormData.get("skill_weight")).toBe("0.75");
    expect(secondFormData.get("include_suggestions")).toBe("true");
  });

  it("renders accurate score ring stroke-dasharray math and headline thresholds", () => {
    expect(getMatchHeadline(75)).toBe("Great match!");
    expect(getMatchHeadline(92)).toBe("Great match!");
    expect(getMatchHeadline(74.9)).toBe("A pretty good match!");
    expect(getMatchHeadline(50)).toBe("A pretty good match!");
    expect(getMatchHeadline(49.9)).toBe("Room to grow");
    expect(getMatchHeadline(20)).toBe("Room to grow");

    const baseResult: MatchResponse = {
      match_score: 74.5,
      skill_score: 70,
      embedding_score: 80,
      matched_skills: [],
      missing_skills: [],
      supporting_lines: {},
      suggestions: null,
      missing_skill_guidance: null,
      suggestions_provider: null,
      discarded_suggestions_count: 0,
    };

    const { rerender, container } = render(
      <ResultView result={{ ...baseResult, match_score: 74.5 }} onBack={() => {}} />,
    );
    const expectedFilled = Number(((74.5 / 100) * SCORE_RING_CIRCUMFERENCE).toFixed(2));
    const progressCircle = container.querySelector('svg circle[stroke-dasharray]');
    expect(progressCircle).toHaveAttribute(
      "stroke-dasharray",
      `${expectedFilled} ${SCORE_RING_CIRCUMFERENCE}`,
    );
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("A pretty good match!");

    rerender(<ResultView result={{ ...baseResult, match_score: 80 }} onBack={() => {}} />);
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("Great match!");

    rerender(<ResultView result={{ ...baseResult, match_score: 42 }} onBack={() => {}} />);
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("Room to grow");
  });

  it("shows 'No missing skills found' and omits the missing-skills hint when missing_skills is empty", async () => {
    const matchPayload: MatchResponse = {
      match_score: 88.0,
      skill_score: 100.0,
      embedding_score: 70.0,
      matched_skills: ["Python"],
      missing_skills: [],
      supporting_lines: {
        Python: ["Shipped Python APIs."],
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

    await user.upload(screen.getByLabelText(/Resume PDF/i), makePdfFile());
    await user.type(screen.getByRole("textbox", { name: /Job Description/i }), "Python role.");
    await user.click(screen.getByRole("button", { name: /Check my match/i }));

    const missingSection = await screen.findByRole("region", { name: /Missing Skills/i });
    expect(within(missingSection).getByText("No missing skills found")).toBeInTheDocument();
    expect(
      screen.queryByText("Add these only if you have used them."),
    ).not.toBeInTheDocument();
  });

  it("updates slider labels live on both tabs and displays full privacy text on Saved jobs", async () => {
    fetchMock.mockImplementation(async (input, init) => {
      const url = String(input);
      if (url === "/api/health") return jsonResponse(DEFAULT_HEALTH);
      if (url === "/api/jobs" && (!init?.method || init.method === "GET")) {
        return jsonResponse({ jobs: [], count: 0, max_jobs_per_session: 20 });
      }
      throw new Error(`Unexpected fetch: ${url}`);
    });

    const user = userEvent.setup();
    render(<App />);

    // Match tab slider live label
    expect(screen.getByText("Meaning 40%")).toBeInTheDocument();
    expect(screen.getByText("Skills 60%")).toBeInTheDocument();
    fireEvent.change(screen.getByRole("slider", { name: /Skill weight/i }), {
      target: { value: "25" },
    });
    expect(screen.getByText("Meaning 75%")).toBeInTheDocument();
    expect(screen.getByText("Skills 25%")).toBeInTheDocument();

    // Saved jobs tab slider live label + full privacy text
    await user.click(screen.getByRole("button", { name: /Saved jobs/i }));
    await screen.findByText("No jobs saved yet. Add a job description on the left to start ranking.");

    expect(screen.getByText("Skills 60%, meaning 40%")).toBeInTheDocument();
    fireEvent.change(screen.getByRole("slider", { name: /Skill weight for ranking/i }), {
      target: { value: "80" },
    });
    expect(screen.getByText("Skills 80%, meaning 20%")).toBeInTheDocument();

    expect(
      screen.getByText(/If ticked, your resume text \(emails, phones and links removed\)/i),
    ).toBeInTheDocument();
    expect(screen.getByText(/NVIDIA/i)).toBeInTheDocument();
    expect(screen.getByText(/Groq/i)).toBeInTheDocument();
    expect(screen.getByText(/is never stored/i)).toBeInTheDocument();
    expect(screen.queryByText(/Sample ranking/i)).not.toBeInTheDocument();
  });

  it("applies rank score tile threshold colors and reveals matched skills and verbatim lines on Details", async () => {
    const jobA: JobResponse = {
      id: "job-a",
      title: "Backend Developer Intern",
      description: "Python and AWS.",
      chunk_count: 1,
      created_at: "2026-12-26T00:00:00Z",
    };
    const jobB: JobResponse = {
      id: "job-b",
      title: "Full-Stack Intern",
      description: "TypeScript and AWS.",
      chunk_count: 1,
      created_at: "2026-12-26T00:01:00Z",
    };
    const jobC: JobResponse = {
      id: "job-c",
      title: "DevOps Trainee",
      description: "Docker, Kubernetes, AWS.",
      chunk_count: 1,
      created_at: "2026-12-26T00:02:00Z",
    };

    fetchMock.mockImplementation(async (input, init) => {
      const url = String(input);
      if (url === "/api/health") return jsonResponse(DEFAULT_HEALTH);
      if (url === "/api/jobs" && (!init?.method || init.method === "GET")) {
        return jsonResponse({ jobs: [jobA, jobB, jobC], count: 3, max_jobs_per_session: 20 });
      }
      if (url === "/api/jobs/rank" && init?.method === "POST") {
        return jsonResponse({
          total_jobs_ranked: 3,
          results: [
            {
              job: jobA,
              match: {
                match_score: 66,
                skill_score: 70,
                embedding_score: 60,
                matched_skills: ["Python"],
                missing_skills: ["AWS", "Docker"],
                supporting_lines: {
                  Python: ["Built FastAPI microservices in Python."],
                },
                suggestions: null,
                missing_skill_guidance: [
                  { skill: "AWS", message: "AWS: add this only if you have used it." },
                  { skill: "Docker", message: "Docker: add this only if you have used it." },
                ],
                suggestions_provider: null,
                discarded_suggestions_count: 0,
              },
            },
            {
              job: jobB,
              match: {
                match_score: 52,
                skill_score: 50,
                embedding_score: 55,
                matched_skills: ["React"],
                missing_skills: ["TypeScript", "AWS"],
                supporting_lines: {
                  React: ["Built React dashboard components."],
                },
                suggestions: null,
                missing_skill_guidance: [
                  { skill: "AWS", message: "AWS: add this only if you have used it." },
                  { skill: "Docker", message: "Docker: add this only if you have used it." },
                ],
                suggestions_provider: null,
                discarded_suggestions_count: 0,
              },
            },
            {
              job: jobC,
              match: {
                match_score: 38,
                skill_score: 30,
                embedding_score: 50,
                matched_skills: ["Linux"],
                missing_skills: ["Docker", "Kubernetes", "AWS"],
                supporting_lines: {
                  Linux: ["Maintained Linux CI runners."],
                },
                suggestions: null,
                missing_skill_guidance: [
                  { skill: "AWS", message: "AWS: add this only if you have used it." },
                  { skill: "Docker", message: "Docker: add this only if you have used it." },
                ],
                suggestions_provider: null,
                discarded_suggestions_count: 0,
              },
            },
          ],
        });
      }
      throw new Error(`Unexpected fetch: ${url}`);
    });

    const user = userEvent.setup();
    render(<App />);

    await user.click(screen.getByRole("button", { name: /Saved jobs/i }));
    await screen.findByText("Backend Developer Intern");

    await user.upload(screen.getByLabelText(/Resume PDF for ranking/i), makePdfFile());
    await user.click(screen.getByRole("button", { name: /Rank my jobs/i }));

    const rankedSection = await screen.findByRole("region", { name: /Ranked Job Results/i });
    expect(screen.queryByText(/Sample ranking/i)).not.toBeInTheDocument();

    const cards = within(rankedSection).getAllByRole("article");
    expect(cards).toHaveLength(3);

    const tileHigh = within(cards[0]).getByText("66");
    expect(tileHigh).toHaveAttribute("data-score-band", "high");
    expect(tileHigh).toHaveClass("rank-tile-high");

    const tileMid = within(cards[1]).getByText("52");
    expect(tileMid).toHaveAttribute("data-score-band", "mid");
    expect(tileMid).toHaveClass("rank-tile-mid");

    const tileLow = within(cards[2]).getByText("38");
    expect(tileLow).toHaveAttribute("data-score-band", "low");
    expect(tileLow).toHaveClass("rank-tile-low");

    const detailsBtn = within(cards[0]).getByRole("button", { name: "Details" });
    expect(detailsBtn).toHaveAttribute("aria-expanded", "false");
    expect(
      within(cards[0]).queryByText("Built FastAPI microservices in Python."),
    ).not.toBeInTheDocument();

    await user.click(detailsBtn);

    expect(
      within(cards[0]).getByRole("button", { name: "Hide details" }),
    ).toHaveAttribute("aria-expanded", "true");
    expect(within(cards[0]).getByText("Python")).toBeInTheDocument();
    expect(
      within(cards[0]).getByText("Built FastAPI microservices in Python."),
    ).toBeInTheDocument();
    const missingInDetails = within(cards[0]).getByRole("region", { name: /Missing Skills/i });
    expect(
      within(missingInDetails).getAllByText("Add these only if you have used them."),
    ).toHaveLength(1);
    expect(
      within(cards[0]).queryByRole("region", { name: /Missing Skill Guidance/i }),
    ).not.toBeInTheDocument();
    expect(
      within(cards[0]).queryByText("AWS: add this only if you have used it."),
    ).not.toBeInTheDocument();
    expect(
      within(cards[0]).queryByText("Docker: add this only if you have used it."),
    ).not.toBeInTheDocument();
  });
});
