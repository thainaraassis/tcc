import { ClipboardCheck, FileUp, Files, Table2 } from "lucide-react"
import { Link } from "react-router-dom"
import {
  Accordion,
  AccordionContent,
  AccordionItem,
  AccordionTrigger,
} from "@/components/ui/accordion"
import { RobSymbol } from "@/components/rob-symbol"

/** The path through a review, in the order the reviewer walks it. */
const STEPS = [
  {
    title: "Envie os PDFs",
    detail: "Os estudos incluídos na revisão, quantos quiser de cada vez.",
    to: "../enviar",
    icon: FileUp,
  },
  {
    title: "Espere a leitura",
    detail:
      "O sistema lê cada PDF e prepara uma sugestão para cada um dos sete domínios do RoB 1. Leva alguns minutos por artigo.",
    to: "../artigos",
    icon: Files,
  },
  {
    title: "Avalie cada artigo",
    detail:
      "Domínio a domínio, leia as citações, veja a sugestão e a justificativa do modelo e registre o seu julgamento.",
    to: "../avaliar",
    icon: ClipboardCheck,
  },
  {
    title: "Veja os resultados e baixe a planilha",
    detail:
      "A página Resultados mostra os seus julgamentos. A planilha traz também a sugestão do modelo em cada domínio.",
    to: "../resultados",
    icon: Table2,
  },
]

const NOTES = [
  {
    title: "O julgamento é sempre seu",
    detail:
      "A sugestão é um ponto de partida para a sua leitura. A ferramenta não substitui a avaliação médica. Por isso, leia as citações, confira no artigo e revise cada domínio antes de registrar o julgamento final.",
  },
  {
    title: "O texto extraído do PDF pode ter erros",
    detail:
      "O sistema pode errar ao extrair o texto do artigo, principalmente em tabelas e em artigos escaneados. Uma citação mostra de onde a sugestão saiu, mas não prova que ela está certa. Na dúvida, confira no PDF original.",
  },
]

export function HowItWorksPage() {
  return (
    <>
      <h1 className="text-[1.625rem] leading-tight font-semibold tracking-tight">
        Como funciona
      </h1>

      <section className="flex flex-col gap-3">
        <h2 className="text-lg font-semibold tracking-tight">Passo a passo</h2>
        <ol className="grid gap-3 sm:grid-cols-2">
          {STEPS.map((step) => (
            <li key={step.title}>
              <Link
                to={step.to}
                relative="path"
                className="flex h-full gap-4 rounded-xl border bg-card px-5 py-4 transition-colors outline-none hover:bg-muted/60 focus-visible:ring-3 focus-visible:ring-ring/50"
              >
                <step.icon
                  aria-hidden
                  className="mt-0.5 size-5 shrink-0 text-muted-foreground"
                />
                <span className="flex flex-col gap-1">
                  <span className="font-medium">{step.title}</span>
                  <span className="text-sm text-muted-foreground">
                    {step.detail}
                  </span>
                </span>
              </Link>
            </li>
          ))}
        </ol>
      </section>

      <section className="flex flex-col gap-3">
        <h2 className="text-lg font-semibold tracking-tight">
          Os dois símbolos
        </h2>
        <ul className="grid gap-3 sm:grid-cols-2">
          <li className="flex items-center gap-3 rounded-xl border bg-card px-5 py-4">
            <RobSymbol judgement="low" variant="dashed" />
            <span>
              <span className="font-medium">Contorno tracejado</span>
              <span className="block text-sm text-muted-foreground">
                Sugestão do modelo, ainda não revisada.
              </span>
            </span>
          </li>
          <li className="flex items-center gap-3 rounded-xl border bg-card px-5 py-4">
            <RobSymbol judgement="low" />
            <span>
              <span className="font-medium">Símbolo cheio</span>
              <span className="block text-sm text-muted-foreground">
                Julgamento que você registrou.
              </span>
            </span>
          </li>
        </ul>
      </section>

      <section className="flex flex-col gap-3">
        <h2 className="text-lg font-semibold tracking-tight">
          O que saber antes de confiar
        </h2>
        <Accordion type="single" collapsible>
          {NOTES.map((note) => (
            <AccordionItem key={note.title} value={note.title}>
              <AccordionTrigger className="py-4 text-base">
                {note.title}
              </AccordionTrigger>
              <AccordionContent className="pb-4 text-[0.9375rem] leading-relaxed text-muted-foreground">
                {note.detail}
              </AccordionContent>
            </AccordionItem>
          ))}
        </Accordion>
      </section>

      <p className="text-sm text-muted-foreground">
        Desenvolvida no IME-USP, no grupo ACS (Agentic Complex Systems) do
        CIAAM, em colaboração com a UNIFESP-EPM e com apoio da TELUS Digital.
      </p>
    </>
  )
}
