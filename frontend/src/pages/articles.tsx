import { useState } from "react"
import { Link, useSearchParams } from "react-router-dom"
import { FileText, RotateCw, Search, TriangleAlert, X } from "lucide-react"
import { toast } from "sonner"
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog"
import {
  Attachment,
  AttachmentAction,
  AttachmentActions,
  AttachmentContent,
  AttachmentDescription,
  AttachmentMedia,
  AttachmentTitle,
  AttachmentTrigger,
} from "@/components/ui/attachment"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import {
  Empty,
  EmptyContent,
  EmptyDescription,
  EmptyHeader,
  EmptyTitle,
} from "@/components/ui/empty"
import { Input } from "@/components/ui/input"
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import { Spinner } from "@/components/ui/spinner"
import type { AnalysisMode, ArticleRow } from "@/api"
import { domains } from "@/data/domains"
import { decidedCount, statusOf, useStore, type Status } from "@/store-context"

/** The four situations the reviewer sees. */
type Tag = "ready" | "running" | "concluded" | "failed"

const TAG_LABEL: Record<Tag, string> = {
  ready: "Pronto para avaliar",
  running: "Em andamento",
  concluded: "Revisado",
  failed: "Com problema",
}

const TAG_OF: Record<Status, Tag> = {
  ready: "ready",
  running: "running",
  concluded: "concluded",
  failed: "failed",
}

const RUNNING_STEP: Partial<Record<ArticleRow["state"], string>> = {
  queued: "Na fila",
  reading: "Lendo o PDF",
  analysing: "O modelo está julgando",
}

/** Why a read article is not being analysed, when the analysis cannot start. */
const HELD: Partial<Record<AnalysisMode, string>> = {
  off: "PDF lido. Falta configurar o serviço de análise neste computador.",
}

const FAILED: Record<ArticleRow["failedAt"], string> = {
  reading:
    "Não foi possível ler este PDF. Tente de novo ou envie outro arquivo.",
  analysis:
    "O PDF foi lido, mas o modelo não terminou de julgar. Tente de novo em alguns minutos.",
}

/** Lower case, no accents, so "revisao" finds "Revisão". */
function fold(text: string): string {
  return text.normalize("NFD").replace(/[̀-ͯ]/g, "").toLowerCase()
}

export function ArticlesPage() {
  const store = useStore()
  const { articles, concluded, analysis } = store
  const [params] = useSearchParams()
  const preset = params.get("filtro") as Status | null
  const [query, setQuery] = useState("")
  const [situation, setSituation] = useState<Tag | "all">(
    preset && preset in TAG_OF ? TAG_OF[preset] : "all"
  )
  const [removing, setRemoving] = useState<ArticleRow | null>(null)

  const rows = articles.map((row) => {
    const status = statusOf(row, concluded)
    return { row, status, tag: TAG_OF[status] }
  })
  const needle = fold(query.trim())
  const shown = rows.filter(
    ({ row, tag }) =>
      (situation === "all" || tag === situation) &&
      fold(`${row.title} ${row.file}`).includes(needle)
  )
  const filtering = needle !== "" || situation !== "all"
  const removingDecided = removing ? decidedCount(store, removing.id) : 0

  return (
    <>
      <div className="flex flex-col gap-2">
        <h1 className="text-[1.625rem] leading-tight font-semibold tracking-tight">
          Artigos
        </h1>
        <p className="text-muted-foreground">
          Todos os arquivos desta revisão. Clique em um artigo para abri-lo.
        </p>
      </div>

      {articles.length > 0 && (
        <div className="flex flex-col gap-2">
          <div className="flex flex-wrap gap-2">
            <div className="relative min-w-64 flex-1">
              <Search
                aria-hidden
                className="pointer-events-none absolute top-1/2 left-3.5 size-4 -translate-y-1/2 text-muted-foreground"
              />
              <Input
                type="search"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                aria-label="Buscar artigos"
                placeholder="Buscar pelo título ou pelo nome do arquivo"
                className="h-10 bg-card pl-10"
              />
            </div>
            <Select
              value={situation}
              onValueChange={(value) => setSituation(value as Tag | "all")}
            >
              <SelectTrigger
                aria-label="Filtrar pela situação"
                className="h-10! w-60 bg-card text-sm"
              >
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="all">Todas as situações</SelectItem>
                {(Object.keys(TAG_LABEL) as Tag[]).map((tag) => (
                  <SelectItem key={tag} value={tag}>
                    {TAG_LABEL[tag]} ({rows.filter((r) => r.tag === tag).length}
                    )
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
          <p role="status" className="text-sm text-muted-foreground">
            {filtering
              ? `${shown.length} de ${articles.length} artigos`
              : `${articles.length} artigo${articles.length === 1 ? "" : "s"}`}
          </p>
        </div>
      )}

      {shown.length === 0 ? (
        <Empty className="border bg-card">
          <EmptyHeader>
            <EmptyTitle className="text-lg">
              {articles.length === 0
                ? "Esta revisão ainda não tem artigos"
                : "Nenhum artigo encontrado"}
            </EmptyTitle>
            <EmptyDescription className="text-sm">
              {articles.length === 0
                ? "Envie os PDFs dos estudos para começar."
                : "Tente outra palavra ou escolha outra situação."}
            </EmptyDescription>
          </EmptyHeader>
          {articles.length === 0 && (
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
        <ul className="flex flex-col gap-2">
          {shown.map(({ row, status, tag }) => {
            const decided = decidedCount(store, row.id)
            const target =
              status === "ready"
                ? "avaliar"
                : status === "concluded"
                  ? "resumo"
                  : null
            const badge =
              tag === "failed"
                ? "destructive"
                : tag === "concluded"
                  ? "outline"
                  : "secondary"
            return (
              <li key={row.id}>
                <Attachment
                  state={
                    tag === "running"
                      ? "processing"
                      : tag === "failed"
                        ? "error"
                        : "done"
                  }
                  className="w-full flex-nowrap items-center text-base"
                >
                  <AttachmentMedia>
                    {tag === "running" ? (
                      <Spinner />
                    ) : tag === "failed" ? (
                      <TriangleAlert aria-hidden />
                    ) : (
                      <FileText aria-hidden />
                    )}
                  </AttachmentMedia>
                  <AttachmentContent>
                    <AttachmentTitle
                      lang={row.title === row.file ? undefined : "en"}
                      className="whitespace-normal!"
                    >
                      {row.title}
                    </AttachmentTitle>
                    <AttachmentDescription className="text-sm whitespace-normal!">
                      {tag === "running" &&
                        ((row.state === "analysing" && HELD[analysis]) ||
                          RUNNING_STEP[row.state])}
                      {tag === "failed" && FAILED[row.failedAt]}
                      {status === "ready" &&
                        (decided > 0
                          ? `${row.file}, ${decided} de ${domains.length} domínios decididos`
                          : row.file)}
                      {status === "concluded" && row.file}
                    </AttachmentDescription>
                    <Badge variant={badge} className="mt-1.5 sm:hidden">
                      {TAG_LABEL[tag]}
                    </Badge>
                  </AttachmentContent>
                  <Badge
                    variant={badge}
                    className="hidden shrink-0 sm:inline-flex"
                  >
                    {TAG_LABEL[tag]}
                  </Badge>
                  {target && (
                    <AttachmentTrigger asChild>
                      <Link
                        to={`${row.id}/${target}`}
                        aria-label={`Abrir ${row.title}`}
                      />
                    </AttachmentTrigger>
                  )}
                  <AttachmentActions className="relative z-20">
                    {tag === "failed" && (
                      <AttachmentAction
                        size="icon"
                        aria-label={`Tentar de novo com ${row.file}`}
                        onClick={() => {
                          store
                            .retry(row.id)
                            .then(() => {
                              setSituation("all")
                              toast("Nova tentativa iniciada", {
                                description: row.file,
                              })
                            })
                            .catch((error: Error) => toast.error(error.message))
                        }}
                      >
                        <RotateCw aria-hidden />
                      </AttachmentAction>
                    )}
                    <AttachmentAction
                      size="icon"
                      aria-label={`Remover ${row.file} da revisão`}
                      onClick={() => setRemoving(row)}
                    >
                      <X aria-hidden />
                    </AttachmentAction>
                  </AttachmentActions>
                </Attachment>
              </li>
            )
          })}
        </ul>
      )}

      <AlertDialog
        open={removing !== null}
        onOpenChange={(open) => !open && setRemoving(null)}
      >
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>Remover este artigo da revisão?</AlertDialogTitle>
            <AlertDialogDescription className="text-base">
              {removingDecided > 0
                ? `${removing?.file} sai da lista e ${
                    removingDecided === 1
                      ? "o julgamento que você registrou para ele sai"
                      : `os ${removingDecided} julgamentos que você registrou para ele saem`
                  } dos resultados.`
                : `${removing?.file} sai da lista. Para avaliá-lo depois, será preciso enviar o PDF de novo.`}
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel className="h-10 px-4 text-sm">
              Manter
            </AlertDialogCancel>
            <AlertDialogAction
              className="h-10 px-4 text-sm"
              onClick={() => {
                if (removing)
                  store
                    .remove(removing.id)
                    .catch((error: Error) => toast.error(error.message))
                setRemoving(null)
              }}
            >
              Remover artigo
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </>
  )
}
