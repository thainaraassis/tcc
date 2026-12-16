<p align="center">
  <img src="docs/img/logo.svg" width="72" alt="Logotipo da plataforma">
</p>

<h1 align="center">Avaliação de risco de viés com modelos de linguagem</h1>

<p align="center">
  Uma plataforma de apoio à revisão sistemática, do prompt direto ao sistema multiagente.
</p>

Um médico revisor envia o PDF de um ensaio clínico e recebe,
para cada um dos sete domínios da ferramenta Cochrane RoB 1.0, uma sugestão de julgamento com a
justificativa e os trechos do artigo que a sustentam. Porém a decisão final é sempre humana.

## Página do projeto
- https://thainaraassis.github.io/tcc
- https://linux.ime.usp.br/~ithat/mac0500/

## Para que serve

**Revisões sistemáticas** reúnem e avaliam os estudos para responder a uma pergunta, seguindo
critérios previamente definidos. Seu objetivo é produzir resultados confiáveis que possam auxiliar
na tomada de decisões. Na medicina baseada em evidências, por exemplo, ajudam a avaliar os
benefícios e riscos de diferentes tratamentos.

Duas de suas etapas são a **coleta de dados** e a **avaliação do risco de viés**, que analisa se a forma como cada estudo foi
conduzido pode ter influenciado seus resultados. É um processo demorado e que envolve
interpretação. Dessa forma, a plataforma atua nessas etapas, sugerindo o julgamento de cada domínio, com
justificativa e evidências rastreáveis no artigo.

## O risco de viés

**Viés** é um erro sistemático que pode levar um estudo a superestimar ou subestimar o efeito de
uma intervenção. A plataforma usa o instrumento **RoB 1** da [Cochrane](https://www.cochrane.org/), que define sete domínios de
risco de viés.

| | Domínio | O que se pergunta |
|---|---|---|
| D1 | Geração da sequência aleatória | O método usado para gerar a sequência de alocação foi adequado? |
| D2 | Ocultação da alocação | Quem incluía os participantes conseguia prever para qual grupo cada um iria? |
| D3 | Cegamento de participantes e equipe | Participantes e equipe sabiam qual intervenção cada pessoa recebeu? |
| D4 | Cegamento da avaliação de desfecho | Quem mediu os desfechos sabia a qual grupo cada participante pertencia? |
| D5 | Dados de desfecho incompletos | As perdas e exclusões foram descritas e tratadas de forma adequada? |
| D6 | Relato seletivo | Os desfechos previstos foram todos relatados? |
| D7 | Outras fontes de viés | Há outro problema que possa ter distorcido o resultado? |

Cada domínio recebe um de três julgamentos:

- **Baixo risco** (+): é improvável que um viés comprometa os resultados.
- **Alto risco** (−): há evidências de risco de uma distorção relevante.
- **Risco incerto** (?): as informações disponíveis, ou a incerteza sobre seu impacto, não permitem
  concluir por baixo ou alto.

O conjunto dos julgamentos pode ser apresentado em uma figura-resumo, com um estudo por linha e
um domínio por coluna:

<p align="center">
  <img src="docs/img/resumo-risco-de-vies.svg" width="520" alt="Exemplo de figura-resumo de risco de viés, com cinco estudos e sete domínios">
</p>

## O que a plataforma faz

O revisor passa por cinco telas, nesta ordem:

- **Envio dos artigos.** O revisor cria uma revisão, informa o desfecho avaliado e envia os PDFs
  dos ensaios clínicos.
- **Acompanhamento.** Cada artigo é lido e analisado em segundo plano. Uma falha é avisada na tela,
  com um botão para tentar de novo.
- **Avaliação, domínio por domínio.** Para cada domínio, a plataforma mostra a sugestão do modelo,
  a justificativa e as citações destacadas no PDF original. O revisor confirma ou altera o julgamento e registra a própria justificativa.
- **Resumo do artigo.** Os julgamentos do revisor e do modelo aparecem lado a lado, com destaque
  para onde o revisor divergiu.
- **Resultados da revisão.** Uma grade com os julgamentos por artigo e domínio, que pode ser
  exportada como planilha.

Por trás das telas, o PDF é convertido em texto, tabelas e imagens, com a posição de cada trecho
na página. O modelo lê esse conteúdo e devolve os julgamentos.

## Como executar

Pré-requisitos: Python 3.12, Node.js e uma chave do [OpenRouter](https://openrouter.ai).

```bash
python3.12 -m venv .venv && .venv/bin/pip install -e ".[dev]"
```

```bash
cp .env.example .env
```

Preencha `OPENROUTER_API_KEY` no `.env`.

```bash
npm --prefix frontend install && npm --prefix frontend run build
```

```bash
.venv/bin/uvicorn rob.web.app:create_app --factory --env-file .env --host 127.0.0.1 --port 8000
```

Abra `http://127.0.0.1:8000`.

## Organização do repositório

| Pasta | Conteúdo |
|---|---|
| `rob/` | Servidor (FastAPI, SQLite) - envio, extração, julgamento e API |
| `frontend/` | Interface (React) |
| `tests/` | Testes automatizados |
| `scripts/`, `config/` | Preparação e verificação do ambiente de extração |
| `index.html` | Página pública do TCC |

## Sobre o trabalho

Trabalho de Conclusão de Curso do Bacharelado em Ciência da Computação do Instituto de Matemática,
Estatística e Ciência da Computação da Universidade de São Paulo (IME-USP).

- **Parceria:** grupo de oncologia da Escola Paulista de Medicina (EPM/UNIFESP)
- **Desenvolvido no** TELUS Digital Research Hub e no grupo
  Agentic Complex Systems (ACS), do CIAAM-USP