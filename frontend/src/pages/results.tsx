import { Link } from "react-router-dom"
import { RobSymbol } from "@/components/rob-symbol"
import { Button } from "@/components/ui/button"
import {
  Empty,
  EmptyContent,
  EmptyDescription,
  EmptyHeader,
  EmptyTitle,
} from "@/components/ui/empty"
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table"
import { api } from "@/api"
import { domains } from "@/data/domains"
import { statusOf, useStore } from "@/store-context"

export function ResultsPage() {
  const store = useStore()
  const { review } = store
  const rows = store.articles.filter(
    (a) => statusOf(a, store.concluded) === "concluded"
  )
  return (
    <>
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div className="flex flex-col gap-2">
          <h1 className="text-[1.625rem] leading-tight font-semibold tracking-tight">
            Resultados
          </h1>
          <p className="text-muted-foreground">
            Os julgamentos de risco de viés dos artigos que você já revisou.
          </p>
        </div>
        {rows.length > 0 && review && (
          <Button asChild className="h-10 px-4 text-sm">
            <a href={api.resultsUrl(review.id)} download>
              Baixar a planilha
            </a>
          </Button>
        )}
      </div>

      {rows.length === 0 ? (
        <Empty className="border bg-card">
          <EmptyHeader>
            <EmptyTitle className="text-lg">
              Nenhum artigo revisado ainda
            </EmptyTitle>
            <EmptyDescription className="text-sm">
              Os resultados aparecem aqui conforme você conclui cada artigo.
            </EmptyDescription>
          </EmptyHeader>
          <EmptyContent>
            <Button asChild variant="outline" className="h-10 px-4 text-sm">
              <Link to="../avaliar" relative="path">
                Ir para Avaliar
              </Link>
            </Button>
          </EmptyContent>
        </Empty>
      ) : (
        <>
          <div className="overflow-x-auto rounded-xl border bg-card">
            <Table className="text-base">
              <TableHeader>
                <TableRow>
                  <TableHead scope="col" className="h-12 px-5">
                    Artigo
                  </TableHead>
                  {domains.map((d) => (
                    <TableHead
                      key={d.id}
                      scope="col"
                      className="w-11 px-1 text-center lg:w-14"
                      title={d.name}
                    >
                      <span aria-hidden>D{d.id}</span>
                      <span className="sr-only">{d.name}</span>
                    </TableHead>
                  ))}
                </TableRow>
              </TableHeader>
              <TableBody>
                {rows.map((row) => {
                  const decisions = store.decisions[row.id] ?? {}
                  return (
                    <TableRow key={row.id}>
                      <TableCell className="min-w-44 px-5 py-3 whitespace-normal">
                        <Link
                          to={`../artigos/${row.id}/resumo`}
                          relative="path"
                          lang="en"
                          className="font-medium underline-offset-4 hover:underline"
                        >
                          {row.title}
                        </Link>
                      </TableCell>
                      {domains.map((d) => (
                        <TableCell key={d.id} className="px-1 py-3 text-center">
                          <RobSymbol judgement={decisions[d.id]?.judgement} />
                        </TableCell>
                      ))}
                    </TableRow>
                  )
                })}
              </TableBody>
            </Table>
          </div>

          <dl className="grid gap-x-8 gap-y-1 text-sm text-muted-foreground sm:grid-cols-2">
            {domains.map((d) => (
              <div key={d.id} className="flex gap-2">
                <dt className="w-8 font-medium text-foreground">D{d.id}</dt>
                <dd>{d.name}</dd>
              </div>
            ))}
          </dl>
        </>
      )}
    </>
  )
}
