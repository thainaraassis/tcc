import {
  useCallback,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from "react"
import { api, type ReviewEntry, type Snapshot } from "@/api"
import { StoreContext, type Data } from "@/store-context"

/** Holds what was read from the server and sends the reviewer's actions to it. */
export function StoreProvider({ children }: { children: ReactNode }) {
  const [reviews, setReviews] = useState<ReviewEntry[] | null>(null)
  const [snapshots, setSnapshots] = useState<Record<string, Snapshot>>({})
  const [missing, setMissing] = useState<string[]>([])

  const refreshReviews = useCallback(async () => {
    setReviews(await api.reviews())
  }, [])

  const refresh = useCallback(async (reviewId: string) => {
    try {
      const snapshot = await api.review(reviewId)
      setSnapshots((all) => ({ ...all, [reviewId]: snapshot }))
    } catch (error) {
      // Only a clear "does not exist" counts; a server that is away may come back.
      if (error instanceof Error && error.message.includes("não existe")) {
        setMissing((all) => [...new Set([...all, reviewId])])
        // Out of the list too, or the front door would send the reviewer back here.
        setReviews((all) => all?.filter((r) => r.id !== reviewId) ?? all)
      }
    }
  }, [])

  useEffect(() => {
    api
      .reviews()
      .then(setReviews)
      .catch(() => setReviews([]))
  }, [refreshReviews])

  const store = useMemo<Data>(() => {
    /** Runs an action and then reads again what it changed. */
    const then =
      (reviewId: string) =>
      async <T,>(action: Promise<T>): Promise<T> => {
        const result = await action
        await Promise.all([refresh(reviewId), refreshReviews()])
        return result
      }
    return {
      reviews,
      snapshots,
      missing,
      refresh,
      decide: async (reviewId, articleId, domainId, decision, suggestionId) => {
        await then(reviewId)(
          api.decide(reviewId, articleId, domainId, decision, suggestionId)
        )
      },
      setOutcome: async (reviewId, outcome) => {
        await then(reviewId)(api.setOutcome(reviewId, outcome))
      },
      retry: (reviewId, articleId) =>
        then(reviewId)(api.retry(reviewId, articleId)),
      remove: (reviewId, articleId) =>
        then(reviewId)(api.remove(reviewId, articleId)),
      addFiles: (reviewId, files) =>
        then(reviewId)(api.sendFiles(reviewId, files)),
      createReview: async (name, outcome) => {
        const review = await api.createReview(name, outcome)
        await refreshReviews()
        return review.id
      },
      removeReview: async (reviewId) => {
        await api.removeReview(reviewId)
        await refreshReviews()
      },
    }
  }, [reviews, snapshots, missing, refresh, refreshReviews])

  return <StoreContext.Provider value={store}>{children}</StoreContext.Provider>
}
