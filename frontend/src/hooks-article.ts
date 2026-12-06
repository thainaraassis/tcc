import { useEffect, useState } from "react"
import { api, type ArticleDetail, type ArticleRow } from "@/api"

/** The article's suggestions, quotes and text; read again when its suggestions change. */
export function useArticleDetail(
  reviewId: string,
  row: ArticleRow | undefined
): ArticleDetail | undefined {
  const [loaded, setLoaded] = useState<{ key: string; detail: ArticleDetail }>()
  const key = row ? `${reviewId}/${row.id}/${row.suggestions.join()}` : ""

  useEffect(() => {
    if (!row) return
    let current = true
    api
      .article(reviewId, row.id)
      .then((detail) => current && setLoaded({ key, detail }))
      .catch(() => undefined)
    return () => {
      current = false
    }
    // `key` stands for the row: it changes exactly when the detail would.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key])

  return loaded?.key === key ? loaded.detail : undefined
}
