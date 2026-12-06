import { useEffect, useState } from "react"
import { Link, useLocation, useParams } from "react-router-dom"
import {
  Check,
  ChevronsUpDown,
  ClipboardCheck,
  CircleHelp,
  FileUp,
  Files,
  House,
  Plus,
  Table2,
  type LucideIcon,
} from "lucide-react"
import { Logo } from "@/components/logo"
import { NewReviewDialog } from "@/components/new-review-dialog"
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu"
import {
  Sidebar,
  SidebarContent,
  SidebarFooter,
  SidebarGroup,
  SidebarGroupContent,
  SidebarGroupLabel,
  SidebarHeader,
  SidebarMenu,
  SidebarMenuBadge,
  SidebarMenuButton,
  SidebarMenuItem,
  SidebarRail,
  useSidebar,
} from "@/components/ui/sidebar"
import { statusOf, useStore } from "@/store-context"

type Entry = {
  label: string
  to: string
  icon: LucideIcon
  badge?: number
  /** Overrides the default "the address matches" rule. */
  active?: boolean
}

/** The review's menu: which review is open and where its things are. */
export function AppSidebar() {
  const { reviewId, articleId } = useParams()
  const { pathname } = useLocation()
  const { setOpenMobile } = useSidebar()
  // On a phone the menu covers the page, so it closes once a page is chosen.
  useEffect(() => {
    setOpenMobile(false)
  }, [pathname, setOpenMobile])
  const { articles, concluded, reviews, review } = useStore()
  const base = `/r/${reviewId}`
  const [creating, setCreating] = useState(false)

  const ready = articles.filter((a) => statusOf(a, concluded) === "ready")

  const places: Entry[] = [
    { label: "Início", to: base, icon: House },
    { label: "Enviar artigos", to: `${base}/enviar`, icon: FileUp },
    {
      label: "Artigos",
      to: `${base}/artigos`,
      icon: Files,
      badge: articles.length || undefined,
    },
    {
      // The work queue; stays lit while an article is open.
      label: "Avaliar",
      to: `${base}/avaliar`,
      icon: ClipboardCheck,
      badge: ready.length || undefined,
      active: pathname === `${base}/avaliar` || Boolean(articleId),
    },
    { label: "Resultados", to: `${base}/resultados`, icon: Table2 },
  ]

  return (
    <Sidebar collapsible="icon">
      <SidebarHeader>
        <SidebarMenu>
          <SidebarMenuItem>
            <DropdownMenu>
              <DropdownMenuTrigger asChild>
                <SidebarMenuButton size="lg" tooltip={review?.name}>
                  <Logo />
                  <span className="grid flex-1 text-left text-sm leading-tight">
                    <span className="truncate font-medium">{review?.name}</span>
                    <span className="truncate text-xs text-muted-foreground">
                      Risco de Viés (RoB 1)
                    </span>
                  </span>
                  <ChevronsUpDown aria-hidden className="ml-auto" />
                </SidebarMenuButton>
              </DropdownMenuTrigger>
              <DropdownMenuContent
                align="start"
                className="w-(--radix-dropdown-menu-trigger-width) min-w-56"
              >
                <DropdownMenuLabel className="text-xs text-muted-foreground">
                  Revisões
                </DropdownMenuLabel>
                {reviews.map((r) => (
                  <DropdownMenuItem key={r.id} asChild>
                    <Link to={`/r/${r.id}`}>
                      <span className="truncate">{r.name}</span>
                      {r.id === review?.id && (
                        <Check aria-hidden className="ml-auto" />
                      )}
                    </Link>
                  </DropdownMenuItem>
                ))}
                <DropdownMenuSeparator />
                <DropdownMenuItem asChild>
                  <Link to={`${base}/revisoes`}>
                    <Files aria-hidden />
                    Todas as revisões
                  </Link>
                </DropdownMenuItem>
                <DropdownMenuItem onSelect={() => setCreating(true)}>
                  <Plus aria-hidden />
                  Começar outra revisão
                </DropdownMenuItem>
              </DropdownMenuContent>
            </DropdownMenu>
            <NewReviewDialog open={creating} onOpenChange={setCreating} />
          </SidebarMenuItem>
        </SidebarMenu>
      </SidebarHeader>

      <SidebarContent>
        <SidebarGroup>
          <SidebarGroupLabel>Revisão</SidebarGroupLabel>
          <SidebarGroupContent>
            <SidebarMenu>
              {places.map((place) => (
                <SidebarMenuItem key={place.label}>
                  <SidebarMenuButton
                    asChild
                    isActive={place.active ?? pathname === place.to}
                    tooltip={place.label}
                  >
                    <Link to={place.to}>
                      <place.icon aria-hidden />
                      <span>{place.label}</span>
                    </Link>
                  </SidebarMenuButton>
                  {place.badge !== undefined && (
                    <SidebarMenuBadge>{place.badge}</SidebarMenuBadge>
                  )}
                </SidebarMenuItem>
              ))}
            </SidebarMenu>
          </SidebarGroupContent>
        </SidebarGroup>
      </SidebarContent>

      <SidebarFooter>
        <SidebarMenu>
          <SidebarMenuItem>
            <SidebarMenuButton
              asChild
              isActive={pathname === `${base}/como-funciona`}
              tooltip="Como funciona"
            >
              <Link to={`${base}/como-funciona`}>
                <CircleHelp aria-hidden />
                <span>Como funciona</span>
              </Link>
            </SidebarMenuButton>
          </SidebarMenuItem>
        </SidebarMenu>
      </SidebarFooter>
      <SidebarRail />
    </Sidebar>
  )
}
