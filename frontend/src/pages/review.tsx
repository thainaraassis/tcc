import { useState, type ReactNode } from "react"
import {
  Navigate,
  useNavigate,
  useParams,
  useSearchParams,
} from "react-router-dom"
import { toast } from "sonner"
import { PdfPage } from "@/components/pdf-page"
import { RobSymbol } from "@/components/rob-symbol"
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Button } from "@/components/ui/button"
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card"
import {
  Empty,
  EmptyDescription,
  EmptyHeader,
  EmptyTitle,
} from "@/components/ui/empty"
import { Field, FieldLabel } from "@/components/ui/field"
import { Item, ItemActions, ItemContent } from "@/components/ui/item"
import { Label } from "@/components/ui/label"
import { RadioGroup, RadioGroupItem } from "@/components/ui/radio-group"
import {
  ResizableHandle,
  ResizablePanel,
  ResizablePanelGroup,
} from "@/components/ui/resizable"
import { ScrollArea } from "@/components/ui/scroll-area"
import { Textarea } from "@/components/ui/textarea"
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group"
import { domains, JUDGEMENT_LABEL, type Judgement } from "@/data/domains"
import { useArticleDetail } from "@/hooks-article"
import { useMediaQuery } from "@/hooks-media"
import { useStore, type Decision } from "@/store-context"
import { cn } from "@/lib/utils"

const OPTIONS: Judgement[] = ["low", "high", "unclear"]

export function ReviewPage() {
  const { reviewId = "", articleId = "" } = useParams()
  const navigate = useNavigate()
  const [params] = useSearchParams()
  const store = useStore()
  const wide = useMediaQuery("(min-width: 64rem)")
  const row = store.articles.find((a) => a.id === articleId)!
  const detail = useArticleDetail(reviewId, row)
  const decisions = store.decisions[articleId] ?? {}
  const firstOpen = domains.find((d) => !decisions[d.id])?.id ?? 1
  const [current, setCurrent] = useState(
    Number(params.get("dominio")) || firstOpen
  )
  const [drafts, setDrafts] = useState<Record<number, Partial<Decision>>>({})
  const [saving, setSaving] = useState(false)
  // The domain whose confirmation was refused for lack of a justification.
  const [unjustified, setUnjustified] = useState<number | null>(null)
  // Which quote the PDF page shows; it starts over when the domain changes.
  const [shown, setShown] = useState({ domain: current, index: 0 })
  const quoteIndex = shown.domain === current ? shown.index : 0

  const domain = domains.find((d) => d.id === current)!
  const draft = drafts[current] ?? decisions[current] ?? {}
  const decided = Object.keys(decisions).length
  const suggested = row.suggestions[current - 1]
  const quotes = detail?.domains[current - 1]?.quotes ?? []
  const suggestion = detail?.domains[current - 1]?.suggestion ?? null
  const next =
    domains.find((d) => d.id > current && !decisions[d.id]) ??
    domains.find((d) => d.id !== current && !decisions[d.id])

  function edit(patch: Partial<Decision>) {
    setDrafts((all) => ({ ...all, [current]: { ...draft, ...patch } }))
  }

  async function confirm() {
    const judgement = draft.judgement
    if (!judgement) return
    const reason = (draft.reason ?? "").trim()
    if (!reason) {
      setUnjustified(current)
      document.getElementById("reason")?.focus()
      return
    }
    setSaving(true)
    try {
      await store.decide(
        articleId,
        current,
        { judgement, reason },
        suggestion?.id ?? null
      )
      toast.success(`Domínio ${current} registrado`, {
        description: JUDGEMENT_LABEL[judgement],
      })
      if (next) setCurrent(next.id)
      else navigate("../resumo", { relative: "path" })
    } catch (error) {
      toast.error((error as Error).message)
    } finally {
      setSaving(false)
    }
  }

  if (row.state !== "ready")
    return <Navigate to="../.." relative="path" replace />

  const reader = (
    <Card className="h-full gap-0 py-0">
      <PdfPage
        reviewId={reviewId}
        articleId={articleId}
        pages={detail?.pages ?? null}
        quotes={quotes}
        index={quoteIndex}
        onIndex={(index) => setShown({ domain: current, index })}
      />
    </Card>
  )

  const panel = (
    <Card className="h-full gap-0 py-0">
      <ScrollArea className="h-full">
        <CardHeader className="pt-6">
          <CardDescription className="text-sm">
            Domínio {domain.id}
          </CardDescription>
          <CardTitle className="text-lg leading-snug tracking-tight">
            {domain.name}
          </CardTitle>
          <p className="text-[0.9375rem]">{domain.question}</p>
        </CardHeader>
        <CardContent className="flex flex-col gap-5 py-5 text-base">
          <Block title="Citações do artigo">
            {quotes.length === 0 ? (
              <Empty className="border border-dashed p-6">
                <EmptyHeader>
                  <EmptyTitle className="text-base">
                    {detail
                      ? "Nenhuma citação encontrada"
                      : "Carregando as citações…"}
                  </EmptyTitle>
                  <EmptyDescription className="text-base">
                    Confira o artigo antes de decidir este domínio.
                  </EmptyDescription>
                </EmptyHeader>
              </Empty>
            ) : (
              quotes.map((quote, i) => (
                <Item
                  key={quote.id}
                  variant="outline"
                  className={cn(
                    "items-baseline bg-background text-[0.9375rem]",
                    // The one whose page is open beside it.
                    i === quoteIndex && "border-primary ring-1 ring-primary"
                  )}
                >
                  <ItemContent>
                    {quote.kind === "visual" && (
                      <span className="text-sm text-muted-foreground">
                        Figura ou tabela, descrita pelo modelo
                      </span>
                    )}
                    <span lang={quote.kind === "visual" ? undefined : "en"}>
                      {quote.text}
                    </span>
                  </ItemContent>
                  <ItemActions>
                    <Button
                      variant="secondary"
                      className="h-8 px-2.5 text-sm"
                      aria-label={
                        quote.page
                          ? `Ver esta citação na página ${quote.page} do PDF`
                          : "Ver esta citação no PDF"
                      }
                      onClick={() => setShown({ domain: current, index: i })}
                    >
                      {quote.page ? `pág. ${quote.page}` : "ver no PDF"}
                    </Button>
                  </ItemActions>
                </Item>
              ))
            )}
          </Block>

          <Alert className="bg-muted/60">
            <AlertTitle className="flex items-center gap-2 text-base">
              <RobSymbol
                judgement={suggested}
                variant="dashed"
                className="size-6 text-sm"
              />
              {suggested
                ? `O modelo sugere ${JUDGEMENT_LABEL[suggested].toLowerCase()}`
                : "O modelo não deixou sugestão para este domínio"}
            </AlertTitle>
            <AlertDescription className="text-[0.9375rem] text-foreground">
              {suggested
                ? suggestion?.reason
                : "Avalie este domínio a partir do artigo."}
            </AlertDescription>
          </Alert>

          <Block title="Seu julgamento" id="judgement-label">
            <RadioGroup
              aria-labelledby="judgement-label"
              value={draft.judgement ?? ""}
              onValueChange={(value) => edit({ judgement: value as Judgement })}
              className="grid-cols-3"
            >
              {OPTIONS.map((option) => (
                <Label
                  key={option}
                  htmlFor={`option-${option}`}
                  className={cn(
                    "flex min-h-20 cursor-pointer flex-col items-center justify-center gap-2 rounded-xl border bg-background p-3 text-center text-sm font-medium transition-colors",
                    "hover:bg-accent has-focus-visible:border-ring has-focus-visible:ring-3 has-focus-visible:ring-ring/50",
                    "has-data-[state=checked]:border-primary has-data-[state=checked]:ring-1 has-data-[state=checked]:ring-primary"
                  )}
                >
                  <RadioGroupItem
                    id={`option-${option}`}
                    value={option}
                    className="sr-only"
                  />
                  <RobSymbol judgement={option} />
                  {JUDGEMENT_LABEL[option]}
                </Label>
              ))}
            </RadioGroup>
          </Block>

          <Field>
            <FieldLabel htmlFor="reason" className="text-sm font-medium">
              Sua justificativa
            </FieldLabel>
            <Textarea
              id="reason"
              rows={3}
              value={draft.reason ?? ""}
              aria-invalid={unjustified === current}
              aria-describedby={
                unjustified === current ? "reason-error" : undefined
              }
              onChange={(e) => {
                setUnjustified(null)
                edit({ reason: e.target.value })
              }}
            />
            {unjustified === current && (
              <p id="reason-error" className="text-sm text-destructive">
                Escreva a sua justificativa antes de confirmar.
              </p>
            )}
          </Field>

          <div className="flex flex-wrap gap-2">
            <Button
              className="h-10 px-4 text-sm"
              disabled={!draft.judgement || saving}
              onClick={confirm}
            >
              {next
                ? "Confirmar e ir para o próximo domínio"
                : "Confirmar e ver o resumo"}
            </Button>
          </div>
        </CardContent>
      </ScrollArea>
    </Card>
  )

  return (
    <main className="flex w-full flex-col gap-4 px-6 py-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <p className="text-muted-foreground">
          {decided} de 7 domínios decididos
        </p>
        {decided === 7 && (
          <Button
            variant="outline"
            className="h-10 px-4 text-sm"
            onClick={() => navigate("../resumo", { relative: "path" })}
          >
            Ir para o resumo
          </Button>
        )}
      </div>

      <ToggleGroup
        type="single"
        aria-label="Os sete domínios"
        value={String(current)}
        onValueChange={(value) => value && setCurrent(Number(value))}
        className="grid w-full grid-cols-[repeat(auto-fit,minmax(7.5rem,1fr))] items-stretch gap-2"
      >
        {domains.map((d) => {
          const decision = decisions[d.id]
          return (
            <ToggleGroupItem
              key={d.id}
              value={String(d.id)}
              className={cn(
                "h-full min-h-18 w-full justify-start gap-2 rounded-xl border bg-card px-2.5 py-2 text-left whitespace-normal",
                "data-[state=on]:border-primary data-[state=on]:bg-card data-[state=on]:ring-1 data-[state=on]:ring-primary"
              )}
            >
              <RobSymbol
                judgement={decision?.judgement ?? row.suggestions[d.id - 1]}
                variant={decision ? "solid" : "dashed"}
                className="size-7 text-base"
              />
              <span className="flex min-w-0 flex-col">
                <span className="text-[0.8125rem] leading-tight font-medium">
                  {d.shortName}
                </span>
                <span className="text-[0.8125rem] font-normal text-muted-foreground">
                  {decision
                    ? "Você decidiu"
                    : row.suggestions[d.id - 1]
                      ? "Sugestão"
                      : "Sem sugestão"}
                </span>
              </span>
            </ToggleGroupItem>
          )
        })}
      </ToggleGroup>

      {wide ? (
        <ResizablePanelGroup
          orientation="horizontal"
          className="h-[max(34rem,calc(100svh-15.5rem))]"
        >
          <ResizablePanel defaultSize="54%" minSize="30%">
            {reader}
          </ResizablePanel>
          <ResizableHandle
            withHandle
            aria-label="Arraste para mudar a largura do artigo"
            className="mx-2 bg-transparent"
          />
          <ResizablePanel defaultSize="46%" minSize="30%">
            {panel}
          </ResizablePanel>
        </ResizablePanelGroup>
      ) : (
        <div className="flex flex-col gap-4">
          <div className="h-[60svh]">{reader}</div>
          {panel}
        </div>
      )}
    </main>
  )
}

function Block({
  title,
  id,
  children,
}: {
  title: string
  id?: string
  children: ReactNode
}) {
  return (
    <section className="flex flex-col gap-2">
      <h3 id={id} className="text-sm font-medium">
        {title}
      </h3>
      {children}
    </section>
  )
}
