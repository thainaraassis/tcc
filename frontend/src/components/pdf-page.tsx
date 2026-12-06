import { ChevronLeft, ChevronRight, ExternalLink } from "lucide-react"
import { api, type Quote } from "@/api"
import { Button } from "@/components/ui/button"
import {
  Empty,
  EmptyContent,
  EmptyDescription,
  EmptyHeader,
  EmptyTitle,
} from "@/components/ui/empty"
import { ScrollArea } from "@/components/ui/scroll-area"

function OpenWholePdf({
  href,
  variant,
}: {
  href: string
  variant: "ghost" | "outline"
}) {
  return (
    <Button asChild variant={variant} className="h-10 px-3 text-sm">
      <a href={href} target="_blank" rel="noreferrer">
        <ExternalLink aria-hidden />
        Abrir o PDF completo
      </a>
    </Button>
  )
}

/** The page of the original PDF where a quote is, with the quote marked on it. */
export function PdfPage({
  reviewId,
  articleId,
  pages,
  quotes,
  index,
  onIndex,
}: {
  reviewId: string
  articleId: string
  pages: number | null
  quotes: Quote[]
  index: number
  onIndex: (index: number) => void
}) {
  const quote = quotes[index]
  const pdf = api.pdfUrl(reviewId, articleId)

  if (!quote)
    return (
      <div className="h-full p-6">
        <Empty className="h-full border border-dashed">
          <EmptyHeader>
            <EmptyTitle className="text-lg">
              Nenhuma página para mostrar
            </EmptyTitle>
            <EmptyDescription className="text-sm">
              Este domínio não tem citação. Abra o PDF completo para conferir o
              artigo.
            </EmptyDescription>
          </EmptyHeader>
          <EmptyContent>
            <OpenWholePdf href={pdf} variant="outline" />
          </EmptyContent>
        </Empty>
      </div>
    )

  const shown = quote.located && quote.page !== null

  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 border-b px-3 py-2 text-sm">
        {shown && (
          <span className="px-1 font-medium">
            Página {quote.page} do arquivo
            {pages && (
              <span className="font-normal text-muted-foreground">
                {" "}
                de {pages}
              </span>
            )}
          </span>
        )}
        {quotes.length > 1 && (
          <span className="flex items-center gap-1">
            <Button
              variant="ghost"
              size="icon"
              className="size-9"
              aria-label="Citação anterior"
              disabled={index === 0}
              onClick={() => onIndex(index - 1)}
            >
              <ChevronLeft aria-hidden />
            </Button>
            <span className="text-muted-foreground">
              Citação {index + 1} de {quotes.length}
            </span>
            <Button
              variant="ghost"
              size="icon"
              className="size-9"
              aria-label="Próxima citação"
              disabled={index === quotes.length - 1}
              onClick={() => onIndex(index + 1)}
            >
              <ChevronRight aria-hidden />
            </Button>
          </span>
        )}
        <span className="ml-auto">
          <OpenWholePdf href={pdf} variant="ghost" />
        </span>
      </div>

      {shown ? (
        <ScrollArea className="min-h-0 flex-1 bg-muted/60">
          <div className="p-6">
            <img
              key={quote.id}
              src={api.evidenceUrl(reviewId, articleId, quote.id)}
              alt={`Página ${quote.page} do PDF, com a citação marcada`}
              className="mx-auto w-full max-w-3xl border bg-white shadow-sm"
            />
          </div>
        </ScrollArea>
      ) : (
        <div className="p-6">
          <Empty className="border border-dashed">
            <EmptyHeader>
              <EmptyTitle className="text-lg">
                Não foi possível localizar esta citação no PDF
              </EmptyTitle>
              <EmptyDescription className="text-sm">
                Abra o PDF completo e procure por ela.
              </EmptyDescription>
            </EmptyHeader>
            <EmptyContent>
              <OpenWholePdf href={pdf} variant="outline" />
            </EmptyContent>
          </Empty>
        </div>
      )}
    </div>
  )
}
