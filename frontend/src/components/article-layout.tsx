import { Link, NavLink, Outlet, useParams } from "react-router-dom"
import { Button } from "@/components/ui/button"
import { useStore } from "@/store-context"
import { cn } from "@/lib/utils"

const STEPS = [
  { to: "avaliar", label: "Avaliar" },
  { to: "resumo", label: "Resumo" },
]

/** Frame of one article: its title and a switch between its two screens. */
export function ArticleLayout() {
  const { articleId } = useParams()
  const { articles } = useStore()
  const row = articles.find((a) => a.id === articleId)

  if (!row) {
    return (
      <main className="mx-auto flex w-full max-w-5xl flex-col items-start gap-4 px-6 pt-20 pb-10">
        <div className="flex flex-col gap-2">
          <h1 className="text-[1.625rem] leading-tight font-semibold tracking-tight">
            Este artigo não está na revisão
          </h1>
          <p className="text-muted-foreground">
            Ele pode ter sido removido da lista.
          </p>
        </div>
        <Button asChild variant="outline" className="h-10 px-4 text-sm">
          <Link to=".." relative="path">
            Ver os artigos da revisão
          </Link>
        </Button>
      </main>
    )
  }

  return (
    <>
      <div className="border-b bg-background">
        <div className="flex flex-wrap items-center justify-between gap-x-8 gap-y-2 py-2 pr-6 pl-18">
          <h1 lang="en" className="text-lg font-semibold tracking-tight">
            {row.title}
          </h1>
          <nav
            aria-label="Telas deste artigo"
            className="flex h-10 items-center rounded-lg bg-muted p-1"
          >
            {STEPS.map((step) => (
              <NavLink
                key={step.to}
                to={step.to}
                className={({ isActive }) =>
                  cn(
                    "flex h-full items-center rounded-md px-4 text-sm font-medium outline-none focus-visible:ring-3 focus-visible:ring-ring/50",
                    isActive
                      ? "bg-background text-foreground shadow-sm"
                      : "text-muted-foreground hover:text-foreground"
                  )
                }
              >
                {step.label}
              </NavLink>
            ))}
          </nav>
        </div>
      </div>
      <Outlet />
    </>
  )
}
