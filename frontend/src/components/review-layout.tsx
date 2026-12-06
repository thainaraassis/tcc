import { useEffect, useLayoutEffect } from "react"
import { Navigate, Outlet, useLocation, useParams } from "react-router-dom"
import { AppSidebar } from "@/components/app-sidebar"
import {
  SidebarInset,
  SidebarProvider,
  SidebarTrigger,
} from "@/components/ui/sidebar"
import { useData, useStore } from "@/store-context"

// How often the open review is read again, to follow the reading of the PDFs.
const REFRESH_MS = 3000

/** Frame of every page inside a review: the side menu and the content. */
export function ReviewLayout() {
  const { loaded, unknown } = useStore()
  const { refresh } = useData()
  const { reviewId = "" } = useParams()
  const { pathname } = useLocation()
  // A new page starts at its top, not where the previous one was scrolled to.
  useLayoutEffect(() => {
    window.scrollTo(0, 0)
  }, [pathname])
  useEffect(() => {
    refresh(reviewId)
    const timer = setInterval(() => {
      if (!document.hidden) refresh(reviewId)
    }, REFRESH_MS)
    return () => clearInterval(timer)
  }, [refresh, reviewId])
  if (unknown) return <Navigate to="/" replace />
  if (!loaded) return null
  return (
    <SidebarProvider>
      <AppSidebar />
      <SidebarInset className="min-w-0 bg-muted/40">
        <SidebarTrigger
          aria-label="Mostrar ou recolher o menu"
          className="absolute top-3 left-3 z-10 size-9"
        />
        <Outlet />
      </SidebarInset>
    </SidebarProvider>
  )
}

/** Centred column for the review-level pages. */
export function PageColumn() {
  return (
    <main className="mx-auto flex w-full max-w-5xl flex-col gap-8 px-6 pt-20 pb-10">
      <Outlet />
    </main>
  )
}
