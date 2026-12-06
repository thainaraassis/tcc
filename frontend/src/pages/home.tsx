import { useState } from "react"
import { Navigate } from "react-router-dom"
import { Logo } from "@/components/logo"
import { NewReviewDialog } from "@/components/new-review-dialog"
import { Button } from "@/components/ui/button"
import { useData } from "@/store-context"

/** The front door: the latest review, or an invitation to start the first one. */
export function HomePage() {
  const { reviews } = useData()
  const [creating, setCreating] = useState(false)

  if (reviews === null) return null
  const latest = reviews.at(-1)
  if (latest) return <Navigate to={`/r/${latest.id}`} replace />

  return (
    <main className="mx-auto flex min-h-svh w-full max-w-5xl flex-col items-start justify-center gap-6 px-6 py-10">
      <Logo className="size-12" />
      <div className="flex flex-col gap-2">
        <h1 className="text-[1.625rem] leading-tight font-semibold tracking-tight">
          Avaliação de risco de viés
        </h1>
        <p className="text-muted-foreground">
          Comece criando uma revisão. Depois é só enviar os PDFs dos estudos e
          avaliar cada artigo com o apoio das sugestões do modelo.
        </p>
      </div>
      <Button className="h-10 px-4 text-sm" onClick={() => setCreating(true)}>
        Criar a primeira revisão
      </Button>
      <NewReviewDialog open={creating} onOpenChange={setCreating} />
    </main>
  )
}
