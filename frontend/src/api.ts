// What the server sends and accepts. Every route lives under /api.

import type { Judgement } from "@/data/domains"

export type ArticleState =
  "queued" | "reading" | "analysing" | "ready" | "failed"

export type Decision = { judgement: Judgement; reason: string }

export type ArticleRow = {
  id: string
  title: string
  file: string
  state: ArticleState
  /** Which step failed, when the state is "failed". */
  failedAt: "reading" | "analysis"
  /** The model's suggestion for domains 1 to 7; null where it left none. */
  suggestions: (Judgement | null)[]
  /** The reviewer's confirmed decisions, keyed by domain number. */
  decisions: Record<string, Decision>
}

export type Review = { id: string; name: string; outcome: string }

export type ReviewEntry = Review & { articles: number; concluded: number }

/** Whether new analyses can start: on, off (not set up) or paused (billing to check). */
export type AnalysisMode = "on" | "off" | "paused"

export type Snapshot = {
  review: Review
  analysis: AnalysisMode
  articles: ArticleRow[]
}

export type Quote = {
  id: number
  kind: "text" | "visual"
  text: string
  /** Null when the quote could not be placed on a page of the PDF. */
  page: number | null
  located: boolean
}

export type Suggestion = {
  id: number
  judgement: Judgement
  reason: string
  missing: string[]
}

export type DomainDetail = {
  id: number
  quotes: Quote[]
  suggestion: Suggestion | null
}

export type ArticleDetail = {
  id: string
  title: string
  file: string
  pages: number | null
  domains: DomainDetail[]
}

export type Sent = {
  accepted: { name: string; alreadyInReview: boolean }[]
  refused: { name: string; title: string; whatToDo: string }[]
}

const FALLBACK = "Não foi possível falar com o servidor. Tente de novo."

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(`/api${path}`, init)
  } catch {
    throw new Error(FALLBACK)
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    throw new Error(typeof body?.detail === "string" ? body.detail : FALLBACK)
  }
  return (response.status === 204 ? undefined : await response.json()) as T
}

function json(method: string, body: unknown): RequestInit {
  return {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  }
}

const at = (reviewId: string) => `/reviews/${encodeURIComponent(reviewId)}`

export const api = {
  reviews: () => request<ReviewEntry[]>("/reviews"),
  createReview: (name: string, outcome: string) =>
    request<Review>("/reviews", json("POST", { name, outcome })),
  review: (reviewId: string) => request<Snapshot>(at(reviewId)),
  setOutcome: (reviewId: string, outcome: string) =>
    request<Review>(at(reviewId), json("PATCH", { outcome })),
  removeReview: (reviewId: string) =>
    request<void>(at(reviewId), { method: "DELETE" }),
  sendFiles: (reviewId: string, files: File[]) => {
    const body = new FormData()
    for (const file of files) body.append("files", file)
    return request<Sent>(`${at(reviewId)}/files`, { method: "POST", body })
  },
  article: (reviewId: string, articleId: string) =>
    request<ArticleDetail>(`${at(reviewId)}/articles/${articleId}`),
  retry: (reviewId: string, articleId: string) =>
    request<void>(`${at(reviewId)}/articles/${articleId}/retry`, {
      method: "POST",
    }),
  remove: (reviewId: string, articleId: string) =>
    request<void>(`${at(reviewId)}/articles/${articleId}`, {
      method: "DELETE",
    }),
  decide: (
    reviewId: string,
    articleId: string,
    domainId: number,
    decision: Decision,
    suggestionId: number | null
  ) =>
    request<Decision>(
      `${at(reviewId)}/articles/${articleId}/decisions/D${domainId}`,
      json("PUT", {
        judgement: decision.judgement,
        justification: decision.reason,
        suggestion_id: suggestionId,
      })
    ),
  pdfUrl: (reviewId: string, articleId: string) =>
    `/api${at(reviewId)}/articles/${articleId}/pdf`,
  evidenceUrl: (reviewId: string, articleId: string, quoteId: number) =>
    `/api${at(reviewId)}/articles/${articleId}/evidence/${quoteId}.png`,
  resultsUrl: (reviewId: string) => `/api${at(reviewId)}/results.csv`,
}
