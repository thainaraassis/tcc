import { useState } from "react"
import { useNavigate } from "react-router-dom"
import { FileText, FileUp, X } from "lucide-react"
import {
  Attachment,
  AttachmentAction,
  AttachmentActions,
  AttachmentContent,
  AttachmentDescription,
  AttachmentMedia,
  AttachmentTitle,
} from "@/components/ui/attachment"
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
import { Button } from "@/components/ui/button"
import { useStore } from "@/store-context"
import { cn } from "@/lib/utils"

// Above this many files, the reviewer confirms before a long reading starts.
const CONFIRM_ABOVE = 50

export function UploadPage() {
  const navigate = useNavigate()
  const { addFiles } = useStore()
  const [chosen, setChosen] = useState<File[]>([])
  const [sending, setSending] = useState(false)
  const [over, setOver] = useState(false)
  const [confirming, setConfirming] = useState(false)

  function receive(files: FileList | null) {
    if (!files?.length) return
    const pdfs = [...files].filter((f) => f.name.toLowerCase().endsWith(".pdf"))
    if (pdfs.length < files.length)
      toast.error("Só arquivos PDF podem ser enviados")
    setChosen((all) => [
      ...all,
      ...pdfs.filter((f) => !all.some((kept) => kept.name === f.name)),
    ])
  }

  async function send() {
    setSending(true)
    try {
      const { accepted, refused } = await addFiles(chosen)
      for (const file of refused)
        toast.error(`${file.name}: ${file.title}`, {
          description: file.whatToDo,
          duration: 12000,
        })
      const fresh = accepted.filter((a) => !a.alreadyInReview).length
      if (accepted.length > fresh)
        toast(
          accepted.length - fresh === 1
            ? "1 arquivo já estava nesta revisão"
            : `${accepted.length - fresh} arquivos já estavam nesta revisão`
        )
      if (fresh > 0) {
        toast.success(
          fresh === 1 ? "1 artigo enviado" : `${fresh} artigos enviados`,
          {
            description: "A leitura já começou. Acompanhe na lista de artigos.",
          }
        )
        navigate("../artigos", { relative: "path" })
      } else setChosen([])
    } catch (error) {
      toast.error((error as Error).message)
    } finally {
      setSending(false)
    }
  }

  return (
    <>
      <div className="flex flex-col gap-2">
        <h1 className="text-[1.625rem] leading-tight font-semibold tracking-tight">
          Enviar artigos
        </h1>
        <p className="text-muted-foreground">
          Envie os PDFs dos estudos incluídos na revisão. A leitura de cada
          artigo leva alguns minutos.
        </p>
      </div>

      <label
        onDragOver={(e) => {
          e.preventDefault()
          setOver(true)
        }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => {
          e.preventDefault()
          setOver(false)
          receive(e.dataTransfer.files)
        }}
        className={cn(
          "flex cursor-pointer flex-col items-center justify-center gap-3 rounded-xl border-2 border-dashed bg-background px-6 py-12 text-center transition-colors",
          chosen.length === 0 && "min-h-60",
          "has-focus-visible:border-ring has-focus-visible:ring-3 has-focus-visible:ring-ring/50",
          over ? "border-primary bg-muted" : "border-input"
        )}
      >
        <FileUp
          aria-hidden
          className="size-8 text-muted-foreground"
          strokeWidth={1.5}
        />
        <span className="text-xl font-medium">Arraste os PDFs para cá</span>
        <Button
          asChild
          variant={chosen.length ? "outline" : "default"}
          className="h-10 px-4 text-sm"
        >
          <span>Escolher arquivos no computador</span>
        </Button>
        <input
          type="file"
          accept="application/pdf"
          multiple
          className="sr-only"
          onChange={(e) => {
            receive(e.target.files)
            e.target.value = ""
          }}
        />
      </label>

      {chosen.length > 0 && (
        <section className="flex flex-col gap-3">
          <h2 className="text-lg font-semibold tracking-tight">
            {chosen.length === 1
              ? "1 arquivo escolhido"
              : `${chosen.length} arquivos escolhidos`}
          </h2>
          <ul className="flex flex-col gap-2">
            {chosen.map(({ name }) => (
              <li key={name}>
                <Attachment className="w-full text-base">
                  <AttachmentMedia>
                    <FileText aria-hidden />
                  </AttachmentMedia>
                  <AttachmentContent>
                    <AttachmentTitle>{name}</AttachmentTitle>
                    <AttachmentDescription>
                      PDF, pronto para enviar
                    </AttachmentDescription>
                  </AttachmentContent>
                  <AttachmentActions>
                    <AttachmentAction
                      size="icon"
                      className="size-10"
                      aria-label={`Tirar ${name}`}
                      onClick={() =>
                        setChosen((all) => all.filter((f) => f.name !== name))
                      }
                    >
                      <X aria-hidden />
                    </AttachmentAction>
                  </AttachmentActions>
                </Attachment>
              </li>
            ))}
          </ul>
          <div>
            <Button
              className="h-10 px-4 text-sm"
              disabled={sending}
              onClick={() =>
                chosen.length > CONFIRM_ABOVE ? setConfirming(true) : send()
              }
            >
              {sending
                ? "Enviando…"
                : chosen.length === 1
                  ? "Enviar 1 artigo"
                  : `Enviar ${chosen.length} artigos`}
            </Button>
          </div>
        </section>
      )}

      <AlertDialog open={confirming} onOpenChange={setConfirming}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>
              Enviar {chosen.length} artigos de uma vez?
            </AlertDialogTitle>
            <AlertDialogDescription className="text-base">
              A leitura de um lote deste tamanho pode levar mais de uma hora.
              Você pode enviar menos agora e o restante depois.
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel className="h-10 px-4 text-sm">
              Voltar sem enviar
            </AlertDialogCancel>
            <AlertDialogAction className="h-10 px-4 text-sm" onClick={send}>
              Enviar os {chosen.length} artigos
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </>
  )
}
