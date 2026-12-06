import { useState, type ReactNode } from "react"
import { toast } from "sonner"
import { Button } from "@/components/ui/button"
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog"
import { Field, FieldLabel } from "@/components/ui/field"
import { Input } from "@/components/ui/input"
import { useStore } from "@/store-context"

/** The field for what a review assesses; shared by the dialog and the new-review form. */
export function OutcomeField({
  value,
  onChange,
}: {
  value: string
  onChange: (value: string) => void
}) {
  return (
    <Field>
      <FieldLabel htmlFor="outcome" className="text-sm">
        Desfecho
      </FieldLabel>
      <Input
        id="outcome"
        value={value}
        onChange={(e) => onChange(e.target.value)}
        className="h-10"
      />
    </Field>
  )
}

/** Lets the reviewer set the outcome of the open review. */
export function ScopeDialog({ children }: { children: ReactNode }) {
  const { review, setOutcome } = useStore()
  const [open, setOpen] = useState(false)
  const [outcome, setDraft] = useState("")

  return (
    <Dialog
      open={open}
      onOpenChange={(next) => {
        if (next) setDraft(review?.outcome ?? "")
        setOpen(next)
      }}
    >
      <DialogTrigger asChild>{children}</DialogTrigger>
      <DialogContent>
        <form
          className="flex flex-col gap-5"
          onSubmit={(e) => {
            e.preventDefault()
            setOutcome(outcome.trim())
              .then(() => {
                setOpen(false)
                toast.success("Desfecho da revisão atualizado")
              })
              .catch((error: Error) => toast.error(error.message))
          }}
        >
          <DialogHeader>
            <DialogTitle>Desfecho desta revisão</DialogTitle>
            <DialogDescription className="text-base">
              Cegamento e dados incompletos dependem do desfecho. O que você
              informar aqui vale para todos os artigos da revisão.
            </DialogDescription>
          </DialogHeader>
          <OutcomeField value={outcome} onChange={setDraft} />
          <DialogFooter>
            <Button type="submit" className="h-10 px-4 text-sm">
              Salvar
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  )
}
