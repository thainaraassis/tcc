import { cn } from "@/lib/utils"

/** The mark: half dashed (the model's suggestion), half solid (the reviewer's judgement). */
export function Logo({ className }: { className?: string }) {
  return (
    <span
      aria-hidden
      className={cn(
        "flex aspect-square size-8 items-center justify-center rounded-lg bg-primary text-primary-foreground",
        className
      )}
    >
      <svg viewBox="8 8 16 16" className="size-1/2 overflow-visible">
        <path d="M16 8A8 8 0 0 1 16 24Z" fill="currentColor" />
        <path
          d="M16 24A8 8 0 0 1 16 8"
          fill="none"
          stroke="currentColor"
          strokeWidth="2"
          strokeDasharray="3.2 2.4"
        />
      </svg>
    </span>
  )
}
