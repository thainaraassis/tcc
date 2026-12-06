import { ChevronRight } from "lucide-react"
import { Link } from "react-router-dom"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import {
  Empty,
  EmptyContent,
  EmptyDescription,
  EmptyHeader,
  EmptyTitle,
} from "@/components/ui/empty"
import {
  Item,
  ItemActions,
  ItemContent,
  ItemGroup,
  ItemTitle,
} from "@/components/ui/item"
import { Progress } from "@/components/ui/progress"
import { domains } from "@/data/domains"
import { decidedCount, statusOf, useStore } from "@/store-context"

type Stage = "started" | "fresh" | "done"

const STAGE_LABEL: Record<Stage, string> = {
  started: "Em andamento",
  fresh: "A avaliar",
  done: "Revisado",
}

const STAGE_ORDER: Stage[] = ["started", "fresh", "done"]

/** The work queue: only articles the reviewer can judge, unfinished ones first. */
export function EvaluatePage() {
  const store = useStore()
  const { articles, concluded } = store

  const rows = articles
    .flatMap((row) => {
      const status = statusOf(row, concluded)
      if (status !== "ready" && status !== "concluded") return []
      const decided = decidedCount(store, row.id)
      const stage: Stage =
        status === "concluded" ? "done" : decided > 0 ? "started" : "fresh"
      return [{ row, stage, decided }]
    })
    .sort((a, b) => STAGE_ORDER.indexOf(a.stage) - STAGE_ORDER.indexOf(b.stage))
  const next = rows.find((r) => r.stage !== "done")
  const waiting = articles.filter(
    (a) => statusOf(a, concluded) === "running"
  ).length

  return (
    <>
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div className="flex flex-col gap-2">
          <h1 className="text-[1.625rem] leading-tight font-semibold tracking-tight">
            Avaliar
          </h1>
          <p className="text-muted-foreground">
            Os artigos que o sistema já leu, com o que falta julgar em cada um.
          </p>
        </div>
        {next && (
          <Button asChild className="h-10 px-4 text-sm">
            <Link to={`../artigos/${next.row.id}/avaliar`} relative="path">
              {next.stage === "started"
                ? "Continuar a avaliação"
                : "Avaliar o próximo artigo"}
            </Link>
          </Button>
        )}
      </div>

      {rows.length === 0 ? (
        <Empty className="border bg-card">
          <EmptyHeader>
            <EmptyTitle className="text-lg">
              {waiting > 0
                ? "Nenhum artigo pronto ainda"
                : "Ainda não há artigos para avaliar"}
            </EmptyTitle>
            <EmptyDescription className="text-sm">
              {waiting > 0
                ? "Os artigos aparecem aqui assim que o sistema termina de ler."
                : "Envie os PDFs dos estudos para começar."}
            </EmptyDescription>
          </EmptyHeader>
          {waiting === 0 && (
            <EmptyContent>
              <Button asChild className="h-10 px-4 text-sm">
                <Link to="../enviar" relative="path">
                  Enviar artigos
                </Link>
              </Button>
            </EmptyContent>
          )}
        </Empty>
      ) : (
        <ItemGroup className="gap-0 overflow-hidden rounded-xl border bg-card">
          {rows.map(({ row, stage, decided }) => (
            <Item
              key={row.id}
              asChild
              className="min-h-20 rounded-none border-0 border-b border-b-border px-5 last:border-b-0"
            >
              <Link
                to={`../artigos/${row.id}/${stage === "done" ? "resumo" : "avaliar"}`}
                relative="path"
              >
                <ItemContent className="gap-2">
                  <ItemTitle lang="en" className="text-base">
                    {row.title}
                  </ItemTitle>
                  <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
                    <Progress
                      aria-hidden
                      value={(decided / domains.length) * 100}
                      className="w-32"
                    />
                    <span className="text-sm text-muted-foreground">
                      {decided} de {domains.length} domínios decididos
                    </span>
                  </div>
                </ItemContent>
                <ItemActions>
                  <Badge
                    variant={
                      stage === "done"
                        ? "outline"
                        : stage === "started"
                          ? "default"
                          : "secondary"
                    }
                  >
                    {STAGE_LABEL[stage]}
                  </Badge>
                  <ChevronRight
                    aria-hidden
                    className="size-5 text-muted-foreground"
                  />
                </ItemActions>
              </Link>
            </Item>
          ))}
        </ItemGroup>
      )}
    </>
  )
}
