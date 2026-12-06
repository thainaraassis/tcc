import { createContext, useContext, useMemo } from "react"
import { useParams } from "react-router-dom"
import type {
  AnalysisMode,
  ArticleRow,
  Decision,
  Review,
  ReviewEntry,
  Sent,
  Snapshot,
} from "@/api"

export type { Decision }

/** Everything read from the server, across all reviews. */
export type Data = {
  /** Null until the list of reviews has arrived. */
  reviews: ReviewEntry[] | null
  snapshots: Record<string, Snapshot>
  /** Reviews the server said it does not have. */
  missing: string[]
  /** Reads a review again; the pages call it on a timer. */
  refresh: (reviewId: string) => Promise<void>
  decide: (
    reviewId: string,
    articleId: string,
    domainId: number,
    decision: Decision,
    suggestionId: number | null
  ) => Promise<void>
  setOutcome: (reviewId: string, outcome: string) => Promise<void>
  retry: (reviewId: string, articleId: string) => Promise<void>
  remove: (reviewId: string, articleId: string) => Promise<void>
  addFiles: (reviewId: string, files: File[]) => Promise<Sent>
  /** Returns the id of the new review. */
  createReview: (name: string, outcome: string) => Promise<string>
  removeReview: (reviewId: string) => Promise<void>
}

/** The data as seen from the review in the address bar. */
export type Store = {
  reviews: ReviewEntry[]
  review: Review | undefined
  /** False until the open review has arrived from the server. */
  loaded: boolean
  /** True when the address names a review the server does not have. */
  unknown: boolean
  analysis: AnalysisMode
  articles: ArticleRow[]
  decisions: Record<string, Record<number, Decision>>
  /** Articles with all seven domains decided. */
  concluded: string[]
  decide: (
    articleId: string,
    domainId: number,
    decision: Decision,
    suggestionId: number | null
  ) => Promise<void>
  setOutcome: (outcome: string) => Promise<void>
  retry: (articleId: string) => Promise<void>
  remove: (articleId: string) => Promise<void>
  addFiles: (files: File[]) => Promise<Sent>
  createReview: (name: string, outcome: string) => Promise<string>
}

export const StoreContext = createContext<Data | null>(null)

export function useData(): Data {
  const data = useContext(StoreContext)
  if (!data) throw new Error("useData must be used inside StoreProvider")
  return data
}

export function useStore(): Store {
  const data = useData()
  const { reviewId = "" } = useParams()
  return useMemo(() => {
    const snapshot = data.snapshots[reviewId]
    const articles = snapshot?.articles ?? []
    return {
      reviews: data.reviews ?? [],
      review: snapshot?.review,
      loaded: Boolean(snapshot),
      unknown: data.missing.includes(reviewId),
      analysis: snapshot?.analysis ?? "on",
      articles,
      decisions: Object.fromEntries(articles.map((a) => [a.id, a.decisions])),
      concluded: articles
        .filter((a) => Object.keys(a.decisions).length === 7)
        .map((a) => a.id),
      decide: (articleId, domainId, decision, suggestionId) =>
        data.decide(reviewId, articleId, domainId, decision, suggestionId),
      setOutcome: (outcome) => data.setOutcome(reviewId, outcome),
      retry: (articleId) => data.retry(reviewId, articleId),
      remove: (articleId) => data.remove(reviewId, articleId),
      addFiles: (files) => data.addFiles(reviewId, files),
      createReview: data.createReview,
    }
  }, [data, reviewId])
}

export type Status = "concluded" | "ready" | "running" | "failed"

/** Collapse the processing states into what the reviewer needs to know. */
export function statusOf(row: ArticleRow, concluded: string[]): Status {
  if (concluded.includes(row.id)) return "concluded"
  if (row.state === "ready") return "ready"
  if (row.state === "failed") return "failed"
  return "running"
}

export function decidedCount(
  store: Pick<Store, "decisions">,
  articleId: string
): number {
  return Object.keys(store.decisions[articleId] ?? {}).length
}
