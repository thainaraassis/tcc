// The seven domains of Cochrane RoB 1 and the three judgements, as the reviewer reads them.

export type Judgement = "low" | "high" | "unclear"

export const JUDGEMENT_LABEL: Record<Judgement, string> = {
  low: "Baixo risco",
  high: "Alto risco",
  unclear: "Risco incerto",
}

export type Domain = {
  id: number
  name: string
  shortName: string
  question: string
}

export const domains: Domain[] = [
  {
    id: 1,
    name: "Geração da sequência aleatória",
    shortName: "Sequência aleatória",
    question: "O método usado para gerar a sequência de alocação foi adequado?",
  },
  {
    id: 2,
    name: "Ocultação da alocação",
    shortName: "Ocultação da alocação",
    question:
      "Quem incluía os participantes conseguia prever para qual grupo cada um iria?",
  },
  {
    id: 3,
    name: "Cegamento de participantes e equipe",
    shortName: "Cegamento de participantes",
    question:
      "Participantes e equipe sabiam qual intervenção cada pessoa recebeu?",
  },
  {
    id: 4,
    name: "Cegamento da avaliação de desfecho",
    shortName: "Cegamento da avaliação",
    question:
      "Quem mediu os desfechos sabia a qual grupo cada participante pertencia?",
  },
  {
    id: 5,
    name: "Dados de desfecho incompletos",
    shortName: "Dados incompletos",
    question:
      "As perdas e exclusões foram descritas e tratadas de forma adequada?",
  },
  {
    id: 6,
    name: "Relato seletivo",
    shortName: "Relato seletivo",
    question: "Os desfechos previstos foram todos relatados?",
  },
  {
    id: 7,
    name: "Outras fontes de viés",
    shortName: "Outras fontes",
    question: "Há outro problema que possa ter distorcido o resultado?",
  },
]
