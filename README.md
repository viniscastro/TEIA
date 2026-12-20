# GameFinder RAG

Recomendador de jogos da Steam a partir de pedidos em linguagem natural, utilizando LLMs e RAG (Retrieval-Augmented Generation) com busca semântica sobre dataset público da Steam.

Projeto desenvolvido para a disciplina **TEIA - IFPE**. A **1ª Unidade** construiu o recomendador RAG; a **2ª Unidade** o expande para um agente com ferramentas, memória, trajetória e confirmação humana.

## Problema e o que o agente faz de novo

Escolher um jogo na Steam é difícil: são dezenas de milhares de títulos, e o usuário pensa em termos de "algo cooperativo, relaxante e barato", não em filtros. Na **1ª Unidade** a aplicação apenas **respondia**: recebia um pedido, recuperava jogos por busca semântica (RAG) e devolvia uma recomendação.

Na **2ª Unidade** o LLM passa a **agir**. O agente decide sozinho quais ferramentas chamar e em que ordem (buscar, comparar, calcular orçamento), lembra do que já foi dito na conversa, **grava** wishlists e relatórios em arquivo, mantém uma wishlist pessoal permanente e **pede confirmação humana** antes de qualquer ação com efeito. Exemplo: "monte uma wishlist de até R$ 25 com jogos cooperativos relaxantes para PC" vira busca → cálculo de orçamento → confirmação → arquivos com links da Steam. Toda a trajetória fica registrada.

## Vídeo de demonstração

[Assista ao vídeo do projeto com diferentes prompts (YouTube, não listado)](https://youtu.be/MSQyCZEoO1w)

## Objetivos do Projeto

- **Busca Semântica:** Permitir que o usuário faça pedidos em linguagem natural (ex.: "jogo cooperativo curto e relaxante para jogar com amigos, até R$ 50").
- **Extração de Filtros com LLM:** Identificar preço máximo, plataformas (Windows, Mac, Linux), modos (coop, multiplayer) e ano de lançamento.
- **RAG com ChromaDB:** Recuperação vetorial de jogos no banco vetorial utilizando embeddings (`nomic-embed-text` e `bge-m3`).
- **Prevenção de Alucinação:** LLM recomenda e justifica apenas os jogos recuperados no contexto, com validação cruzada de `app_id`.
- **Interface Interativa (Gradio):** Demonstração didática dos conceitos de tokenização, embeddings, espaço vetorial (mapa UMAP 2D), temperatura e comparação Com RAG vs Sem RAG.

## Arquitetura Técnica

```mermaid
flowchart TD
    User([Usuário / Interface Gradio]) -->|1. Pedido em linguagem natural| Parser[src/query_parser.py]
    Parser -->|2. Prompt Few-Shot / Zero-Shot| LLM_Parse[LLM: Extração de Filtros JSON]
    LLM_Parse -->|3. JSON estruturado| Retriever[src/retriever.py]
    
    Retriever -->|4. Vetor da query| Chroma[(ChromaDB: games_nomic / games_bge)]
    Chroma -->|5. Top K jogos + Metadados| Retriever
    Retriever -->|6. Jogos filtrados + distâncias| Recommender[src/recommender.py]
    
    Recommender -->|7. Prompt com contexto dos jogos| LLM_Rec[LLM: Síntese e Recomendação]
    LLM_Rec -->|8. JSON com 5 melhores escolhas + motivos| Validator[Validação anti-alucinação]
    Validator -->|9. Cards HTML + Painel Didático| User
```

### Fluxo Agêntico (Unidade 2)

```mermaid
flowchart TD
    User([Usuário / Aba Agente U2]) -->|Pedido| Agent[src/agent.py: laço ReAct]
    Agent -->|JSON com pensamento + ação| LLM[LLM: decide próxima ação]
    Agent --> Mem[(src/memory.py: janela + resumo + preferências)]
    LLM -->|action| Tools[src/tools.py: ferramentas Pydantic]
    Tools -->|leitura| Catalog[(Catálogo + ChromaDB)]
    Tools -->|efeito| Confirm{Confirmação humana?}
    Confirm -->|Aprovar| Storage[src/storage.py: wishlist/relatório]
    Confirm -->|Recusar| Agent
    Tools -->|observação| Agent
    Agent -->|final_answer| User
    Agent -.->|cada passo| Logs[(logs/agent/sessão.jsonl)]
```

## Estrutura do Projeto

```text
TEIA/
├── app.py                 # Interface Gradio (ponto de entrada)
├── requirements.txt       # Dependências do projeto
├── .env.example           # Modelo de configuração de ambiente
├── .gitignore
├── README.md
├── DOCUMENTACAO_AGENTE.md # Documentação do agente mapeada aos requisitos da U2
├── data/
│   ├── raw/               # CSV original do dataset (ignorado no git)
│   ├── processed/         # games.parquet limpo e caches UMAP
│   ├── chroma/            # Banco vetorial ChromaDB (ignorado no git)
│   ├── wishlists/         # Saídas do agente (.json/.md/.html) (ignorado no git)
│   └── reports/           # Relatórios gerados pelo agente (ignorado no git)
├── logs/
│   └── agent/             # Trajetórias JSONL por sessão (ignorado no git)
├── src/
│   ├── config.py          # Configurações centralizadas (.env)
│   ├── data_prep.py       # Limpeza e preparação do dataset
│   ├── indexer.py         # Geração de embeddings e indexação
│   ├── tokens.py          # Contagem e inspeção de tokens
│   ├── llm.py             # Cliente de LLM unificado (Ollama)
│   ├── query_parser.py    # Extração de filtros via LLM (Few-Shot/Zero-Shot)
│   ├── retriever.py       # Busca vetorial + filtros + relaxamento
│   ├── recommender.py     # Pipeline RAG completo com validação
│   ├── similar.py         # Jogos parecidos com X
│   ├── viz.py             # Projeção UMAP 2D com Plotly
│   ├── tools.py           # Ferramentas do agente (Pydantic) + execução
│   ├── agent.py           # Laço ReAct, sessão, confirmação e trajetória
│   ├── memory.py          # Janela deslizante + sumarização + preferências
│   ├── storage.py         # Wishlists/relatórios com deep links e path safety
│   ├── wishlist.py        # Minha Wishlist: lista pessoal persistente, busca por nome e HTML
│   ├── trajectory.py      # Log JSONL das trajetórias
│   └── prompts/           # Prompts versionados (.txt)
├── tests/
│   ├── test_agent_unit.py     # Testes unitários do núcleo agêntico
│   ├── test_wishlist.py       # Testes do módulo da wishlist pessoal
│   ├── test_wishlist_tools.py # Testes das ferramentas de wishlist
│   └── test_wishlist_agent.py # Testes do agente com a wishlist
├── eval/
│   ├── queries.json       # Pedidos de teste com jogos esperados
│   ├── evaluate.py        # Benchmark hit@5: Sem RAG vs RAG
│   ├── results.md         # Tabela de resultados
│   ├── agent_scenarios.json  # Cenários do agente (U2)
│   ├── agent_evaluate.py     # Avaliação do agente (U2)
│   └── agent_results.md      # Resultados da avaliação do agente
├── scripts/
│   ├── download_dataset.py # Download do dataset
│   ├── inspect_data.py     # Inspeção inicial do dataset
│   └── smoke_test.py       # Teste rápido do LLM e embeddings
└── docs/
    └── superpowers/       # Especificação e plano de implementação da wishlist
```

## Mapeamento Didático do Edital

| Conteúdo Curricular | Onde é Abordado | Arquivo/Local |
|---------------------|-----------------|---------------|
| **Tokenização (BPE)** | Visualização interativa de tokens com `cl100k_base`, contagem e truncamento | `src/tokens.py`, Aba "Como Funciona" |
| **Embeddings** | Geração com `nomic-embed-text` e `bge-m3`, comparação de similaridade de cosseno | `src/llm.py`, `src/indexer.py`, Aba "Como Funciona" |
| **Espaço Vetorial** | Mapa 2D com UMAP, agrupamentos semânticos, visualização interativa | `src/viz.py`, Aba "Mapa Vetorial 2D" |
| **Mecanismo de Atenção/Transformer** | Explicação didática na interface | Aba "Como Funciona" |
| **Engenharia de Prompt (Few-Shot/Zero-Shot)** | Extração de filtros com exemplos, comparação few-shot vs zero-shot | `src/prompts/parse_query.txt`, `src/prompts/parse_query_zeroshot.txt`, `src/query_parser.py` |
| **RAG (Retrieval-Augmented Generation)** | Pipeline completo com recuperação vetorial, contexto, validação anti-alucinação | `src/retriever.py`, `src/recommender.py`, `src/prompts/recommend.txt` |

## Como Executar

### 1. Pré-requisitos
- **Python 3.10 a 3.12**
- **Ollama** ([ollama.com](https://ollama.com)) instalado com os modelos:
```bash
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
ollama pull bge-m3
```

### 2. Configuração do Ambiente
```bash
# Clone o repositório
git clone https://github.com/viniscastro/TEIA.git
cd TEIA

# Crie e ative o ambiente virtual
python -m venv .venv
# No Windows:
.\.venv\Scripts\activate
# No Linux/Mac:
source .venv/bin/activate

# Instale as dependências
pip install -r requirements.txt

# Configure as variáveis de ambiente
cp .env.example .env
```

> **Windows com acento no caminho (ex.: `C:\Users\Vinícius\...`):** o ChromaDB não grava o índice vetorial em disco quando o caminho tem acento, e as coleções ficam ilegíveis depois da indexação. Defina no `.env` um diretório sem acento, por exemplo `CHROMA_DIR=C:/Users/Public/teia_chroma`, **antes** de rodar `python -m src.indexer`.

> **Importante:** todas as etapas abaixo pressupõem o venv ativo (o prompt deve mostrar `(.venv)`). Sem ele, o Python global não encontrará as dependências (chromadb, gradio, etc.).

### 3. Preparação dos Dados e Indexação

> **Nota:** os módulos do projeto são executados a partir da raiz com `python -m` (e não `python src/arquivo.py`, que falha porque os imports usam o pacote `src`). O `app.py` é a exceção: por estar na raiz, pode ser executado diretamente.

```bash
# (Opcional) Baixar dataset bruto
python scripts/download_dataset.py

# Preparar dataset limpo (gera data/processed/games.parquet)
python -m src.data_prep

# Gerar embeddings e indexar no ChromaDB
python -m src.indexer

# Gerar mapa vetorial UMAP (opcional, mas recomendado)
python -m src.viz --collection all --max-samples 3000
```

### 4. Executar a Aplicação
```bash
# Iniciar interface Gradio
python app.py
```
Acesse: [http://localhost:7860](http://localhost:7860)

### 5. Avaliação (Opcional)
```bash
# Executar benchmark automatizado
python -m eval.evaluate
```
Os resultados serão salvos em `eval/results.md`.

## Funcionalidades da Interface

A interface possui 6 abas principais (a primeira pertence à Unidade 2):

1. **Agente (U2)** - Agente com ferramentas, memória, trajetória e confirmação humana. Pede uma wishlist ou relatório e aprova/recusa a gravação antes de executar.
2. **Recomendar** - Digite seu pedido em linguagem natural, veja filtros extraídos, candidatos recuperados, métricas (tokens/tempo) e recomendações validadas com links para Steam. Suporte a modo com/sem RAG. Abaixo dos cards, um seletor guarda o jogo escolhido na wishlist.
3. **Minha Wishlist** - Sua lista pessoal e persistente (`data/wishlists/minha_wishlist.json`): cada jogo com preço, tags e link direto para a página na Steam. Dá para remover jogos, adicionar manualmente pela busca por nome, ou pedir ao agente ("coloque tal jogo na minha wishlist").
4. **Parecidos com...** - Selecione um jogo e encontre os 8 mais similares vetorialmente.
5. **Como Funciona** - Painel didático com tokenizador interativo, comparador de embeddings, teste de temperatura e explicações sobre os conceitos.
6. **Mapa Vetorial 2D** - Visualização interativa UMAP com pontos coloridos por gênero, tooltips e possibilidade de visualizar agrupamentos semânticos.

## Expansão Agêntica (Unidade 2)

Na Unidade 2 o recomendador RAG evolui para um **agente** que decide quais ferramentas usar, mantém memória da conversa, registra a trajetória e pede confirmação humana antes de qualquer ação com efeito colateral.

Documentação completa da implementação, mapeada aos requisitos da unidade: `DOCUMENTACAO_AGENTE.md`.

### Ferramentas

| Ferramenta | Tipo | Descrição |
|---|---|---|
| `buscar_jogos` | leitura | Busca semântica no ChromaDB com filtros (preço, plataforma, coop, multiplayer, ano). |
| `detalhes_jogo` | leitura | Metadados completos de um `app_id`. |
| `jogos_parecidos` | leitura | Vizinhos vetoriais de um jogo. |
| `calcular_orcamento` | leitura | Soma preços e verifica se cabem no orçamento. |
| `salvar_wishlist` | **efeito** | Gera `.json`, `.md` e `.html` com deep links da Steam em `data/wishlists/` e adiciona os jogos à lista pessoal (aba Minha Wishlist), sem duplicar. |
| `gerar_relatorio` | **efeito** | Gera relatório em Markdown em `data/reports/`. |
| `adicionar_wishlist` | lista pessoal | Adiciona um jogo (pelo **nome**) à Minha Wishlist. Sem confirmação; se o nome for ambíguo, o agente pergunta qual. |
| `remover_wishlist` | lista pessoal | Remove um jogo (pelo nome) da Minha Wishlist. Sem confirmação. |
| `listar_wishlist` | leitura | Lista os jogos da Minha Wishlist com preço e link da Steam. |

`salvar_wishlist` **exporta** uma wishlist nova em arquivos e também inclui os jogos na lista pessoal (com confirmação); depois de confirmar, a conversa lista os jogos incluídos; `adicionar_wishlist`/`remover_wishlist` mexem na **lista pessoal permanente** e não pedem confirmação, porque o usuário digita o jogo e a ação é reversível.

### Memória

Memória de curto prazo com três estratégias combinadas (`src/memory.py`):

- **Janela deslizante** (`AGENT_MEMORY_WINDOW`, 6 mensagens): só as últimas mensagens vão ao LLM.
- **Sumarização** do histórico antigo, quando a conversa passa de `AGENT_SUMMARY_TRIGGER_TOKENS` (1200 tokens).
- **Preferências** (orçamento, plataforma, coop, multiplayer, ano) em um dicionário que nunca é resumido.

**Justificativa:** o agente roda em um modelo local de 7B parâmetros, em CPU, com contexto curto e lento. Enviar o histórico completo encareceria cada passo e aumentaria o risco de o modelo se perder. A janela mantém o custo estável, e a sumarização preserva o fio da conversa sem estourar o contexto. As preferências ficam fora do resumo porque são exatamente o que o resumo mais corre o risco de perder (por exemplo, "até R$ 25"), e o agente precisa delas em todo turno.

### Segurança

- Ferramentas com efeito (`requires_confirmation=True`) **pausam** o laço e mostram um resumo + argumentos para aprovação humana.
- Após execução, a ação é marcada e **não pode ser repetida** com os mesmos argumentos.
- Nomes de arquivo são normalizados (slug) e confinados aos diretórios do projeto (proteção contra path traversal).
- A recomendação só usa jogos recuperados/validados do catálogo local; `app_id`s inexistentes são bloqueados.

### Trajetória

Cada sessão grava `logs/agent/<session_id>.jsonl` com pensamento, ferramenta, argumentos, observação, status e duração. A aba **Agente (U2)** exibe a trajetória em uma tabela em tempo real.

### Como usar

Na aba **Agente (U2)**, exemplos de pedidos:

- "Monte uma wishlist de até R$ 25 com jogos cooperativos relaxantes para PC."
- "Gere um relatório com 3 jogos de estratégia por turnos baratos."
- "Quais jogos de fazenda cabem em R$ 30? Não salve nada."
- "Coloque Stardew Valley na minha wishlist." / "Tire Stardew Valley da minha wishlist." / "O que tem na minha wishlist?"

O agente usa `qwen2.5:7b` (`AGENT_MODEL`), que escolhe as ferramentas com mais acerto que o `qwen2.5:3b`, ao custo de ser mais lento em CPU (a primeira mensagem pode levar ~20 s para carregar o modelo). O modelo das demais abas é configurável em `LLM_MODEL`. Se o Ollama abortar a geração por repetição de tokens (erro 500), o agente tenta de novo até 3 vezes com `repeat_penalty` maior e temperatura mais alta.

### Testes e avaliação do agente

```bash
# Testes unitários (sem LLM)
python -m pytest tests -q

# Validação dos cenários (sem LLM)
python -m eval.agent_evaluate --dry-run

# Avaliação real do agente (usa o LLM configurado)
python -m eval.agent_evaluate --limit 1
python -m eval.agent_evaluate
```

Os resultados são salvos em `eval/agent_results.md` com métricas de conclusão, uso de ferramentas, segurança da confirmação, alucinação e orçamento.

## Tecnologias Utilizadas

- **LLM/Embeddings:** Ollama (qwen2.5:7b, nomic-embed-text, bge-m3)
- **Vector DB:** ChromaDB
- **Framework Web:** Gradio
- **Visualização:** Plotly, UMAP
- **Processamento:** pandas, numpy, scikit-learn
- **Agente:** Pydantic (schemas das ferramentas) e laço ReAct próprio
- **Tokenização:** tiktoken (cl100k_base)

## Limitações e Próximos Passos

- **Indexação completa:** As coleções precisam estar totalmente indexadas para melhor cobertura
- **Avaliação:** Os `expected_app_ids` no `eval/queries.json` são exemplos e podem precisar de ajuste conforme o dataset real
- **Provedores alternativos:** Suporte a NVIDIA/HuggingFace está estruturado mas não totalmente implementado
- **Destaque dinâmico no mapa:** Funcionalidade preparada para evolução futura

## Autores
- [Jefferson Felipe](https://github.com/isjustjefferson)
- [Vinícius Castro](https://github.com/viniscastro) 
