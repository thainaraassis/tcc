import { useState } from "react"
import { useNavigate } from "react-router-dom"
import { OutcomeField } from "@/components/scope-dialog"
import { Button } from "@/components/ui/button"
import {
  Dialog,
  DialogClose,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog"
import { Field, FieldGroup, FieldLabel } from "@/components/ui/field"
import { Input } from "@/components/ui/input"
import { toast } from "sonner"
import { useData } from "@/store-context"

/** Starts a new review and takes the reviewer to its upload page. */
export function NewReviewDialog({
  open,
  onOpenChange,
}: {
  open: boolean
  onOpenChange: (open: boolean) => void
}) {
  const navigate = useNavigate()
  const { createReview } = useData()
  const [name, setName] = useState("")
  const [outcome, setOutcome] = useState("")

  return (
    <Dialog
      open={open}
      onOpenChange={(next) => {
        if (next) {
          setName("")
          setOutcome("")
        }
        onOpenChange(next)
      }}
    >
      <DialogContent>
        <form
          className="flex flex-col gap-5"
          onSubmit={(e) => {
            e.preventDefault()
            createReview(name.trim() || "Revisão sem nome", outcome.trim())
              .then((id) => {
                onOpenChange(false)
                navigate(`/r/${id}/enviar`)
              })
              .catch((error: Error) => toast.error(error.message))
          }}
        >
          <DialogHeader>
            <DialogTitle>Nova revisão</DialogTitle>
            <DialogDescription className="text-justify text-base">
              Dê um nome e diga qual desfecho a revisão avalia. O desfecho é
              opcional e pode ser definido depois, no Início da revisão.
            </DialogDescription>
          </DialogHeader>
          <FieldGroup>
            <Field>
              <FieldLabel htmlFor="review-name" className="text-sm">
                Nome da revisão
              </FieldLabel>
              <Input
                id="review-name"
                value={name}
                onChange={(e) => setName(e.target.value)}
                className="h-10"
              />
            </Field>
            <OutcomeField value={outcome} onChange={setOutcome} />
          </FieldGroup>
          <DialogFooter>
            <DialogClose asChild>
              <Button
                type="button"
                variant="outline"
                className="h-10 px-4 text-sm"
              >
                Cancelar
              </Button>
            </DialogClose>
            <Button type="submit" className="h-10 px-4 text-sm">
              Criar revisão
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  )
}
