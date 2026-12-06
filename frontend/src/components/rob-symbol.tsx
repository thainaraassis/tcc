import { cn } from "@/lib/utils"
import { JUDGEMENT_LABEL, type Judgement } from "@/data/domains"

const GLYPH: Record<Judgement, string> = { low: "+", high: "−", unclear: "?" }

const SOLID: Record<Judgement, string> = {
  low: "bg-rob-low text-white",
  high: "bg-rob-high text-white",
  unclear: "bg-rob-unclear text-foreground",
}

const DASHED: Record<Judgement, string> = {
  low: "border-rob-low text-rob-low",
  high: "border-rob-high text-rob-high",
  unclear: "border-rob-unclear-ink text-rob-unclear-ink",
}

type Props = {
  judgement?: Judgement | null
  /** Solid is a human decision; dashed is the model's suggestion. */
  variant?: "solid" | "dashed"
  className?: string
}

/** The +, − and ? circles of the Cochrane risk-of-bias summary figure. */
export function RobSymbol({ judgement, variant = "solid", className }: Props) {
  const base =
    "inline-flex size-8 shrink-0 items-center justify-center rounded-full text-lg leading-none font-semibold"
  if (!judgement) {
    return (
      <span
        aria-hidden
        className={cn(base, "border-2 border-dashed border-border", className)}
      />
    )
  }
  return (
    <span
      role="img"
      aria-label={JUDGEMENT_LABEL[judgement]}
      className={cn(
        base,
        variant === "solid"
          ? SOLID[judgement]
          : cn("border-2 border-dashed", DASHED[judgement]),
        className
      )}
    >
      {GLYPH[judgement]}
    </span>
  )
}
