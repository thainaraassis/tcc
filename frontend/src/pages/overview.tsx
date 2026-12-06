import { Link } from "react-router-dom"
import { ScopeDialog } from "@/components/scope-dialog"
import { Button } from "@/components/ui/button"
import {
  Item,
  ItemActions,
  ItemContent,
  ItemDescription,
  ItemTitle,
} from "@/components/ui/item"
import { cn } from "@/lib/utils"
import { decidedCount, statusOf, useStore } from "@/store-context"

/** One slice of the review's articles; the brand blues, never the judgement colours. */
type Slice = {
  label: [one: string, many: string]
  count: number
  swatch: string
  to: string
}

/** The review at a glance: where its articles stand, what it assesses, what is next. */
export function OverviewPage() {
  const store = useStore()
  const { articles, concluded, review } = store
  const of = (status: ReturnType<typeof statusOf>) =>
    articles.filter((a) => statusOf(a, concluded) === status)
  const ready = of("ready")
  const started = ready.filter((a) => decidedCount(store, a.id) > 0)
  const fresh = ready.filter((a) => !started.includes(a))
  const done = of("concluded").length

  const slices: Slice[] = [
    {
      label: ["revisado", "revisados"],
      count: done,
      swatch: "bg-primary",
      to: "resultados",
    },
    {
      label: ["em andamento", "em andamento"],
      count: started.length,
      swatch: "bg-primary-mid",
      to: "avaliar",
    },
    {
      label: ["a avaliar", "a avaliar"],
      count: fresh.length,
      swatch: "bg-primary-soft",
      to: "avaliar",
    },
    {
      label: ["sendo lido pelo sistema", "sendo lidos pelo sistema"],
      count: of("running").length,
      swatch: "bg-foreground/12",
      to: "artigos?filtro=running",
    },
    {
      label: ["com problema", "com problema"],
      count: of("failed").length,
      swatch: "bg-destructive",
      to: "artigos?filtro=failed",
    },
  ].filter((slice) => slice.count > 0) as Slice[]

  const next = started[0] ?? fresh[0]
  const action = next
    ? {
        label: started[0]
          ? "Continuar a avaliação"
          : "Avaliar o próximo artigo",
        to: `artigos/${next.id}/avaliar`,
      }
    : articles.length === 0
      ? { label: "Enviar artigos", to: "enviar" }
      : done === articles.length
        ? { label: "Ver os resultados", to: "resultados" }
        : null

  return (
    <>
      <div className="flex flex-wrap items-end justify-between gap-4">
        <h1 className="text-[1.625rem] leading-tight font-semibold tracking-tight">
          {review?.name}
        </h1>
        {action && (
          <Button asChild className="h-10 px-4 text-sm">
            <Link to={action.to}>{action.label}</Link>
          </Button>
        )}
      </div>

      <section className="flex flex-col gap-4 rounded-xl border bg-card p-5">
        {articles.length === 0 ? (
          <p className="text-muted-foreground">
            Esta revisão ainda não tem artigos. Comece enviando os PDFs.
          </p>
        ) : (
          <>
            <h2 className="text-lg font-semibold tracking-tight">
              {done} de {articles.length}{" "}
              {articles.length === 1 ? "artigo revisado" : "artigos revisados"}
            </h2>
            <div aria-hidden className="flex h-3 gap-0.5">
              {slices.map((slice) => (
                <span
                  key={slice.label[1]}
                  style={{ flexGrow: slice.count }}
                  className={cn(
                    "basis-0 first:rounded-l-full last:rounded-r-full",
                    slice.swatch
                  )}
                />
              ))}
            </div>
            <ul className="flex flex-wrap gap-x-6 gap-y-2">
              {slices.map((slice) => (
                <li key={slice.label[1]}>
                  <Link
                    to={slice.to}
                    className="flex items-center gap-2 underline-offset-4 hover:underline"
                  >
                    <span
                      aria-hidden
                      className={cn("size-3 rounded-full", slice.swatch)}
                    />
                    <span>
                      <span className="font-semibold tabular-nums">
                        {slice.count}
                      </span>{" "}
                      {slice.label[slice.count === 1 ? 0 : 1]}
                    </span>
                  </Link>
                </li>
              ))}
            </ul>
          </>
        )}
      </section>

      <Item variant="outline" className="min-h-16 bg-card px-5">
        <ItemContent>
          {review?.outcome ? (
            <>
              <ItemDescription>Desfecho avaliado</ItemDescription>
              <ItemTitle className="text-base">{review.outcome}</ItemTitle>
            </>
          ) : (
            <>
              <ItemTitle className="text-base">
                Desfecho ainda não definido
              </ItemTitle>
              <ItemDescription>
                Defina o desfecho para as sugestões de cegamento e de dados
                incompletos ficarem mais precisas.
              </ItemDescription>
            </>
          )}
        </ItemContent>
        <ItemActions>
          <ScopeDialog>
            <Button variant="outline" className="h-10 px-4 text-sm">
              {review?.outcome ? "Alterar" : "Definir o desfecho"}
            </Button>
          </ScopeDialog>
        </ItemActions>
      </Item>
    </>
  )
}
