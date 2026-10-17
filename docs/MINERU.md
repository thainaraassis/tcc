# Extração de PDFs com MinerU

A plataforma usa MinerU 4.0.10, Standard com OCR local. A configuração efetiva está em
`rob/extraction/mineru.py`. Não existe um JSON documental duplicando os parâmetros de execução.

## Componentes

- `rob/extraction/mineru.py`: subprocessos, servidor visual local, configuração e timeout.
- `rob/extraction/artifacts.py`: leitura do ZIP, validação da saída e conversão para texto por página.
- `rob/extraction/worker.py`: fila SQLite, publicação atômica, trechos FTS5 e repetição.
- `rob/web/routes.py`: acesso ao PDF original mediante o token da revisão. Os artefatos permanecem internos.

Identificação operacional: `mineru`, versão de integração `4.0.10-adapter1`. A versão do adaptador
identifica a transformação do conteúdo e seus offsets. Registros anteriores conservam seus
identificadores e continuam acessíveis pelos documentos já associados às revisões. Não há migração
ou reprocessamento automático desses documentos. Um novo envio em outra revisão pode gerar uma
extração com a identificação atual, pois o cache exige correspondência exata da versão.

A migração aditiva `002_extraction.sql` cria `extraction_job` e `extraction_artifact`. O worker
consome somente tarefas vinculadas à versão atual; tarefas de outros fluxos ficam intactas.

## Dependências e modelos

O Python da aplicação e o Python do MinerU ficam em ambientes separados. Use Python 3.12 e `uv`.

Os arquivos de `config/mineru/` têm funções operacionais:

- `requirements.lock.txt`: instalação de dependências com versões e hashes fixados.
- `models.json`: revisões, caminhos relativos e hashes dos modelos e configurações auxiliares locais.

Recursos necessários:

| Repositório | Revisão |
|---|---|
| `opendatalab/MinerU-4_models_onnx` | `358310b4f64b95f9fefc372ad899356e4111f376` |
| `jinzhenj/MinerU2.5-Pro-2605-1.2B-GGUF` | `9185688a0495e1577d521a757c7c0b62dd38ca48` |

Prepare as duas subpastas de modelos com os arquivos indicados em `models.json`, copiando recursos
locais verificados ou baixando as revisões explícitas dos respectivos repositórios. O script valida
a existência e os hashes locais; ele não baixa os modelos automaticamente. O manifesto contém
apenas modelos e configurações auxiliares: metadados do Git e marcadores de download não são
exigidos pela verificação da plataforma.

Na raiz do checkout:

```sh
uv sync --extra dev
PYTHONPATH=. .venv/bin/python scripts/prepare_mineru.py \
  --destination data/mineru-runtime --models-from /caminho/modelos
```

O destino deve ser novo. A alternativa `--copy-packages /caminho/ambiente/.venv` copia pacotes de
um ambiente local existente, somente no mesmo sistema operacional, arquitetura e Python 3.12.
O lançador é recriado para o novo ambiente. As versões instaladas são registradas em
`preparation.json` para diagnóstico. A cópia não verifica conformidade com o lock; prefira a
instalação padrão para garantir as versões e os hashes definidos nele.

A preparação local foi validada por cópia independente de pacotes e modelos em macOS ARM64;
instalação limpa pela rede e outros sistemas ainda não foram validados. O mecanismo de bloqueio
usa `fcntl`, portanto não há suporte validado para Windows.

## Ativação

```sh
ROB_DATA_DIR=data \
  .venv/bin/uvicorn rob.web.app:create_app --factory --host 127.0.0.1 --port 8000 --workers 1
```

Abra `http://127.0.0.1:8000`, guarde o endereço da revisão e envie qualquer PDF aceito pela validação
de upload. A aplicação não depende de um catálogo de artigos ou de identificadores externos.

| Variável | Padrão | Função |
|---|---|---|
| `ROB_EXTRACTION` | `mineru` | Extração ativa por padrão; `disabled` desativa o worker explicitamente |
| `ROB_DATA_DIR` | `data` | PDFs, banco e tentativas |
| `ROB_MINERU_EXECUTABLE` | `$ROB_DATA_DIR/mineru-runtime/.venv/bin/mineru-kit` | Executável |
| `ROB_MINERU_MODELS` | `$ROB_DATA_DIR/mineru-runtime/models` | Modelos locais |
| `ROB_MINERU_HOME` | `$ROB_DATA_DIR/mineru-runtime/home` | Cache e bloqueio de execução |
| `ROB_MINERU_PORT` | `0` | Porta livre automática, sempre em loopback |
| `ROB_MINERU_TIMEOUT` | `3600` | Prazo total em segundos |

A execução define Standard, OCR, todas as páginas, ZIP, análise adicional de imagens desativada,
ONNX, tabelas em CPU, janela de duas páginas e recursos auxiliares de LLM desativados.
O VLM local usa llama-cpp, um slot, contexto completo solicitado (`--ctx-size 0`), quatro threads
para processamento e `--n-gpu-layers 99`. Desativar os recursos auxiliares não remove o modelo visual.

O servidor é iniciado por tentativa e encerrado em conclusão, falha, timeout ou cancelamento
normal. Após encerramento forçado ou queda da máquina, confira processos órfãos antes de reiniciar.
Os bloqueios valem para os diretórios compartilhados; ambientes independentes não têm um limite
global de concorrência. Um slot não representa um limite rígido de memória.

## Conteúdo, armazenamento e interface

O PDF original permanece armazenado por SHA-256. Cada tentativa tem um diretório próprio:

```text
extractions/task-N/attempt-N-ID/
```

Ele preserva o ZIP e todos os arquivos nativos em `files/`, incluindo JSONs, Markdown, imagens e
recortes. Também guarda texto interno, proveniência, manifesto com hashes, comandos, ambiente,
configuração efetiva e logs. `execution.json` registra entrada, duração e estado;
`failure.json` registra falhas de processamento ou interpretação.

O texto interno é construído dos blocos estruturados por página, preservando tabelas HTML/Markdown,
legendas e notas. Os offsets identificam páginas físicas do PDF enviado. A aplicação não recorta ou
reorganiza páginas. Para arquivos previamente recortados fora da plataforma, a referência continua
sendo o arquivo recebido; a origem anterior não é inferida.

Coordenadas ausentes permanecem nulas. Caixas nativas localizam blocos, não palavras ou células
individuais. Legendas e notas podem possuir caixas próprias. Blocos sem texto não recebem spans
fictícios. Cada bloco textual completo vira um trecho, indexado pelo FTS5 existente.

A tela permite acompanhar estados, atualizar o andamento, repetir falhas e abrir o PDF original
em outra aba. O texto extraído e os artefatos são mantidos internamente, sem tela de leitura nem
rota de download. Ainda não há destaques de evidências sobre o PDF.

A leitura concluída marca a tarefa como `done` e o artigo como `partial`: este último informa que
a avaliação de risco de viés ainda não está implementada. Não indica extração incompleta de páginas.
Reenvios reutilizam a extração quando artigo, extrator e versão coincidem. Extrações publicadas não
são sobrescritas, preservando as referências de texto existentes.

## Testes genéricos

```sh
.venv/bin/pytest
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/mypy rob
```

O script de integração aceita um manifesto JSON com os PDFs que você indicar. Os caminhos são
relativos ao manifesto ou absolutos. Exemplo de entradas para executar o extrator:

```json
[
  {"pdf": "artigo-digital.pdf"},
  {"pdf": "artigo-digitalizado.pdf"}
]
```

```sh
PYTHONPATH=. .venv/bin/python scripts/validate_mineru.py \
  --inputs /caminho/entradas.json --output data/validacao-nova --runtime data/mineru-runtime
```

O diretório de saída deve ser novo. A execução usa o fluxo HTTP e o worker em um banco separado.
Os testes não exigem tabelas: também aceitam PDFs sem tabelas e páginas sem texto.

Para testar somente a integração com uma saída já gravada, acrescente `--recorded`. Cada entrada
precisa também informar `archive`, `input_sha256` e `archive_sha256`. Forneça o ZIP correspondente
aquele PDF; os hashes são conferidos antes de reutilizá-lo. Este modo não executa inferência.

O resultado fica em `validation.json`, e as entradas efetivamente usadas em `inputs.json`.
É possível conferir conteúdo nativo e limites de páginas sem executar novamente o extrator:

```sh
PYTHONPATH=. .venv/bin/python scripts/check_mineru_content.py data/validacao-nova
```

Essa verificação cobre transporte do conteúdo, legendas, notas e referências de página; não
certifica a correção científica da saída. Valores, grupos, momentos e unidades relevantes devem
ser conferidos no PDF. O HTTP de teste usa TestClient, não uma sessão de usabilidade no navegador.

## Desativação

Encerre normalmente e reinicie com `ROB_EXTRACTION=disabled`. O worker fica desativado e os dados
são preservados. Não é necessário remover tabelas, documentos ou modelos.
