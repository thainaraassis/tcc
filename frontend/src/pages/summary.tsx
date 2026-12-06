import { Link, useNavigate, useParams } from "react-router-dom"
import { RobSymbol } from "@/components/rob-symbol"
import { Button } from "@/components/ui/button"
import { domains, JUDGEMENT_LABEL, type Judgement } from "@/data/domains"
import { useArticleDetail } from "@/hooks-article"
import { statusOf, useStore } from "@/store-context"

/** One side of a domain: who judged, what, and why. */
function Side({
  who,
  judgement,
  reason,
  dashed,
}: {
  who: string
  judgement?: Judgement | null
  reason: string
  dashed?: boolean
}) {
  return (
    <div className="flex gap-3">
      <RobSymbol
        judgement={judgement}
        variant={dashed ? "dashed" : "solid"}
        className="size-7 text-base"
      />
      <div className="flex min-w-0 flex-col gap-0.5">
        <p className="text-[0.9375rem]">
          <span className="text-muted-foreground">{who}:</span>{" "}
          {judgement && (
            <span className="font-medium">
              {JUDGEMENT_LABEL[judgement].toLowerCase()}
            </span>
          )}
        </p>
        {reason && <p className="text-sm text-muted-foreground">{reason}</p>}
      </div>
    </div>
  )
}

export function SummaryPage() {
  const { reviewId = "", articleId = "" } = useParams()
  const navigate = useNavigate()
  const store = useStore()
  const row = store.articles.find((a) => a.id === articleId)!
  const detail = useArticleDetail(reviewId, row)
  const decisions = store.decisions[articleId] ?? {}
  const decided = Object.keys(decisions).length
  const concluded = store.concluded.includes(articleId)
  const changed = domains.filter(
    (d) =>
      decisions[d.id] && decisions[d.id].judgement !== row.suggestions[d.id - 1]
  ).length
  const nextArticle = store.articles.find(
    (a) => a.id !== articleId && statusOf(a, store.concluded) === "ready"
  )

  return (
    <main className="mx-auto flex max-w-4xl flex-col gap-6 px-6 py-10">
      <div className="flex flex-col gap-2">
        <h2 className="text-[1.625rem] leading-tight font-semibold tracking-tight">
          {concluded ? "Artigo revisado" : "Ainda faltam domínios"}
        </h2>
        <p className="text-muted-foreground">
          {decided} de 7 domínios decididos
          {decided > 0 &&
            `, ${changed} diferente${changed === 1 ? "" : "s"} da sugestão do modelo`}
          .
        </p>
      </div>

      <ol className="overflow-hidden rounded-xl border bg-card">
        {domains.map((d) => {
          const decision = decisions[d.id]
          const suggestion = row.suggestions[d.id - 1]
          return (
            <li
              key={d.id}
              className="flex flex-col gap-3 border-b px-5 py-4 last:border-b-0"
            >
              <div className="flex items-center justify-between gap-4">
                <h3 className="font-medium">{d.name}</h3>
                <Button
                  asChild
                  variant={decision ? "ghost" : "outline"}
                  className="h-10 px-4 text-sm"
                >
                  <Link to={`../avaliar?dominio=${d.id}`} relative="path">
                    {decision ? "Alterar" : "Decidir"}
                  </Link>
                </Button>
              </div>
              <div className="grid gap-x-8 gap-y-3 sm:grid-cols-2">
                <Side
                  who="Você"
                  judgement={decision?.judgement}
                  reason={decision ? decision.reason : "Falta decidir."}
                />
                <Side
                  who="Modelo"
                  judgement={suggestion}
                  reason={
                    suggestion
                      ? (detail?.domains[d.id - 1]?.suggestion?.reason ?? "")
                      : "Sem sugestão."
                  }
                  dashed
                />
              </div>
            </li>
          )
        })}
      </ol>

      <div className="flex flex-wrap items-center gap-3">
        {concluded && nextArticle && (
          <Button
            className="h-10 px-4 text-sm"
            onClick={() =>
              navigate(`../../${nextArticle.id}/avaliar`, { relative: "path" })
            }
          >
            Avaliar o próximo artigo
          </Button>
        )}
        {concluded && (
          <Button asChild variant="outline" className="h-10 px-4 text-sm">
            <Link to="../../../resultados" relative="path">
              Ver os resultados da revisão
            </Link>
          </Button>
        )}
        {!concluded && (
          <span className="text-muted-foreground">
            Decida os {7 - decided} domínios que faltam para concluir.
          </span>
        )}
      </div>
    </main>
  )
}
