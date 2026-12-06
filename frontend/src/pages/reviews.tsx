import { useState } from "react"
import { Link, useNavigate } from "react-router-dom"
import { ChevronRight, Trash2 } from "lucide-react"
import { toast } from "sonner"
import type { ReviewEntry } from "@/api"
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
import { NewReviewDialog } from "@/components/new-review-dialog"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import {
  Item,
  ItemActions,
  ItemContent,
  ItemDescription,
  ItemGroup,
  ItemTitle,
} from "@/components/ui/item"
import { useData, useStore } from "@/store-context"

/** Every review kept here. */
export function ReviewsPage() {
  const [creating, setCreating] = useState(false)
  const [removing, setRemoving] = useState<ReviewEntry | null>(null)
  const { reviews, review } = useStore()
  const { removeReview } = useData()
  const navigate = useNavigate()

  async function remove(entry: ReviewEntry) {
    try {
      await removeReview(entry.id)
      toast.success("Revisão excluída", { description: entry.name })
      if (entry.id === review?.id) navigate("/")
    } catch (error) {
      toast.error((error as Error).message)
    }
  }

  return (
    <>
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div className="flex flex-col gap-2">
          <h1 className="text-[1.625rem] leading-tight font-semibold tracking-tight">
            Revisões
          </h1>
          <p className="text-muted-foreground">
            Cada revisão guarda os seus artigos e os seus julgamentos em
            separado.
          </p>
        </div>
        <Button className="h-10 px-4 text-sm" onClick={() => setCreating(true)}>
          Começar outra revisão
        </Button>
      </div>
      <NewReviewDialog open={creating} onOpenChange={setCreating} />

      <ItemGroup className="gap-3">
        {reviews.map((r) => {
          return (
            <div key={r.id} className="flex items-center gap-2">
              <Item
                asChild
                variant="outline"
                className="min-h-16 flex-1 bg-card px-5"
              >
                <Link to={`/r/${r.id}`}>
                  <ItemContent>
                    <ItemTitle className="text-base">
                      {r.name}
                      {r.id === review?.id && (
                        <Badge variant="secondary">Aberta agora</Badge>
                      )}
                    </ItemTitle>
                    <ItemDescription>
                      {r.articles} artigo{r.articles === 1 ? "" : "s"},{" "}
                      {r.concluded} revisado{r.concluded === 1 ? "" : "s"}
                    </ItemDescription>
                  </ItemContent>
                  <ItemActions>
                    <ChevronRight
                      aria-hidden
                      className="size-5 text-muted-foreground"
                    />
                  </ItemActions>
                </Link>
              </Item>
              <Button
                variant="ghost"
                size="icon"
                className="size-10 text-muted-foreground"
                aria-label={`Excluir a revisão ${r.name}`}
                onClick={() => setRemoving(r)}
              >
                <Trash2 aria-hidden />
              </Button>
            </div>
          )
        })}
      </ItemGroup>

      <AlertDialog
        open={removing !== null}
        onOpenChange={(open) => !open && setRemoving(null)}
      >
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>Excluir esta revisão?</AlertDialogTitle>
            <AlertDialogDescription className="text-base">
              {removing?.articles
                ? `${removing.name} sai da lista com ${
                    removing.articles === 1
                      ? "o seu artigo"
                      : `os seus ${removing.articles} artigos`
                  } e com os julgamentos que você registrou. Não dá para desfazer.`
                : `${removing?.name} sai da lista. Não dá para desfazer.`}
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel className="h-10 px-4 text-sm">
              Manter
            </AlertDialogCancel>
            <AlertDialogAction
              variant="destructive"
              className="h-10 px-4 text-sm"
              onClick={() => {
                if (removing) void remove(removing)
                setRemoving(null)
              }}
            >
              Excluir revisão
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </>
  )
}
