# Documentação do Agente GameFinder (Unidade 2)

Na Unidade 2, o recomendador RAG construído na Unidade 1 deixa de apenas **responder** e passa a **agir**: o LLM decide quais ferramentas chamar, em que ordem, mantém memória da conversa, registra a trajetória e pede confirmação humana antes de qualquer ação com efeito colateral.

Este documento explica como a implementação atende ao enunciado da 2ª Unidade.

## Ideia Geral

Na Unidade 1 o fluxo era `pedido → parser → retriever → LLM → recomendação`. Na Unidade 2 esse fluxo evolui para um **agente ReAct** que, a cada passo, decide entre chamar uma ferramenta ou responder, usando o RAG como apenas mais uma ferramenta de busca que ele decide quando usar (RAG agêntico).

## Arquitetura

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

| Módulo | Responsabilidade |
|--------|------------------|
| `src/agent.py` | Laço ReAct, sessão, decisão de ação vs. resposta, confirmação humana |
| `src/tools.py` | Ferramentas com schema Pydantic, validação de argumentos e execução |
| `src/memory.py` | Memória de curto prazo: janela deslizante, sumarização e preferências |
| `src/trajectory.py` | Registro da trajetória em arquivo JSONL |
| `src/storage.py` | Gravação segura de wishlist/relatório com deep links da Steam |
| `src/wishlist.py` | Minha Wishlist: lista pessoal persistente (JSON atômico), resolução de nome para jogo, busca no catálogo e HTML |
| `src/prompts/agent_system.txt` | System prompt que orienta o agente e declara as ferramentas |
| `app.py` | Abas "Agente (U2)", "Recomendar" e "Minha Wishlist" na interface Gradio |

## Laço ReAct

O núcleo do agente é o laço `_loop` em `src/agent.py`, que executa até `AGENT_MAX_ITERATIONS`:

1. **Invoca o LLM** (`src/llm.py`, modelo `AGENT_MODEL`) com o system prompt + memória recente.
2. **Interpreta a decisão** (`_normalize_decision`) no formato JSON:
   - Ação: `{"thought": "...", "action": "...", "action_input": {...}}`
   - Resposta final: `{"thought": "...", "final_answer": "..."}`
3. **Valida a ação**: a ferramenta existe? os argumentos são válidos (Pydantic)? não é duplicada? não estourou o limite de buscas?
4. **Executa ou pausa**: ferramentas de leitura executam direto; ferramentas de efeito pausam e aguardam confirmação.
5. **Registra a observação** na memória e na trajetória, e repete o laço.

Quando o LLM devolve `final_answer`, o laço encerra e a resposta é exibida ao usuário.

## Ferramentas

As ferramentas são declaradas em `src/tools.py` com schemas Pydantic e um `ToolSpec` (nome, descrição, modelo de argumentos, função e flag de confirmação). O `describe_tools()` gera a lista de assinaturas que é injetada no system prompt.

| Ferramenta | Tipo | Schema de argumentos | Descrição |
|------------|------|----------------------|-----------|
| `buscar_jogos` | leitura | `BuscarJogosArgs` | Busca semântica (RAG) no ChromaDB com filtros de preço, plataforma, coop, multiplayer e ano. |
| `detalhes_jogo` | leitura | `DetalhesJogoArgs` | Metadados completos de um `app_id`. |
| `jogos_parecidos` | leitura | `JogosParecidosArgs` | Jogos vetorialmente similares a um `app_id`. |
| `calcular_orcamento` | leitura | `CalcularOrcamentoArgs` | Soma preços e verifica se cabem no orçamento. |
| `salvar_wishlist` | **efeito** | `SalvarWishlistArgs` | Grava `.json`, `.md` e `.html` com deep links da Steam em `data/wishlists/` e adiciona os jogos à lista pessoal (sem duplicar). |
| `gerar_relatorio` | **efeito** | `GerarRelatorioArgs` | Gera relatório em Markdown em `data/reports/`. |
| `adicionar_wishlist` | lista pessoal | `AdicionarWishlistArgs` | Adiciona um jogo, dito pelo **nome**, à Minha Wishlist. O código resolve o `app_id` (os jogos que o agente acabou de mostrar desempatam); se o nome for ambíguo devolve candidatos em vez de escolher. |
| `remover_wishlist` | lista pessoal | `RemoverWishlistArgs` | Remove da Minha Wishlist; a busca considera só jogos que já estão na lista. |
| `listar_wishlist` | leitura | `ListarWishlistArgs` | Lista a Minha Wishlist com preço e link da Steam. |

O requisito pede **no mínimo três ferramentas, pelo menos uma que age** (grava/cria arquivo). Aqui há **nove**: **duas com efeito e confirmação humana** (`salvar_wishlist` e `gerar_relatorio`, que exportam arquivos) e **três da lista pessoal** (`adicionar_wishlist`, `remover_wishlist`, `listar_wishlist`). As duas que alteram a lista pessoal **não pedem confirmação**: o usuário nomeia o jogo no próprio pedido e a ação é reversível (basta remover). Elas ficam fora da trava de chamadas repetidas, porque "adicionar, remover e adicionar de novo" é um uso legítimo.

## Memória

A memória de curto prazo (`src/memory.py`, classe `ConversationMemory`) combina três estratégias, declaradas e justificadas:

- **Janela deslizante:** apenas as últimas `AGENT_MEMORY_WINDOW` (6) mensagens são enviadas ao LLM, controlando o tamanho do contexto.
- **Sumarização:** quando o histórico ultrapassa a janela e o total de tokens passa de `AGENT_SUMMARY_TRIGGER_TOKENS` (1200), as mensagens antigas são resumidas pelo próprio LLM.
- **Preferências:** restrições importantes (orçamento, plataforma, coop, multiplayer, ano) ficam num dicionário que **nunca é resumido**, garantindo consistência entre turnos.

O RAG da Unidade 1 virou a ferramenta `buscar_jogos`: o agente decide **quando** consultar o ChromaDB, em vez de fazê-lo sempre.

## Trajetória

Cada passo do agente é registrado por `src/trajectory.py` em `logs/agent/<session_id>.jsonl`, com `timestamp`, `step`, `thought`, `action`, `action_input`, `observation`, `status` e `duration`. A aba **Agente (U2)** exibe a trajetória em tempo real numa tabela (`trajectory_dataframe`), atendendo ao requisito de tornar visíveis as chamadas, argumentos, resultados e o número de passos.

## Segurança

O requisito R4 é atendido por quatro mecanismos:

- **Limite de iterações:** `AGENT_MAX_ITERATIONS=8` interrompe o laço caso o agente não conclua.
- **Validação de argumentos:** toda chamada passa por `validate_args` (Pydantic); argumentos inválidos geram observação de erro e não executam.
- **Sem código arbitrário:** nenhuma ferramenta usa `eval`/`exec`; só funções fixas do catálogo.
- **Confirmação humana:** ferramentas com `requires_confirmation=True` **pausam** o laço e só executam após aprovação explícita (`confirm_agent`). Ao cancelar, nenhum arquivo é gravado.

Reforços adicionais:

- Uma ação com efeito já executada **não pode ser repetida** com os mesmos argumentos (dedup via `_effect_key`).
- Nomes de arquivo são normalizados (slug) e confinados ao diretório do projeto (`_safe_path`), protegendo contra path traversal.
- O agente só cita jogos retornados pelas ferramentas; `app_id`s inexistentes são bloqueados (anti-alucinação).

## Interface

A aba **Agente (U2)** em `app.py` oferece:

- **Chatbot** para a conversa com o agente.
- **Grupo de confirmação** que aparece apenas quando há ação com efeito pendente, com botões **Confirmar ação** e **Cancelar**.
- **Trajetória** (tabela) e **Status** (passos/pendente/finalizado) em tempo real.
- **Nova sessão** para reiniciar o estado.

O agente usa `qwen2.5:7b` (`AGENT_MODEL`), mais acertado na escolha de ferramentas que o `3b`, ao custo de ser mais lento em CPU.

## Atendimento aos Requisitos da Unidade 2

| Requisito do enunciado | Como foi atendido | Onde |
|------------------------|-------------------|------|
| Ferramentas próprias com schema (Pydantic), ≥3, ≥1 com efeito | 6 ferramentas, 2 com efeito | `src/tools.py` |
| LLM decide quais ferramentas chamar e em que ordem | Laço ReAct (`_loop`) | `src/agent.py` |
| Memória de curto prazo com estratégia declarada | Janela + sumarização + preferências | `src/memory.py` |
| RAG como ferramenta de busca (RAG agêntico) | `buscar_jogos` decide quando usar o ChromaDB | `src/tools.py` |
| Trajetória visível (chamadas, argumentos, resultados, nº passos) | JSONL + tabela no Gradio | `src/trajectory.py`, `app.py` |
| R4. Limite de iterações | `AGENT_MAX_ITERATIONS=8` | `src/config.py`, `src/agent.py` |
| R4. Validação de argumentos | `validate_args` (Pydantic) | `src/tools.py` |
| R4. Sem execução de código arbitrário (eval) | Só funções fixas do catálogo | `src/tools.py` |
| R4. Confirmação humana antes de ação com efeito | `requires_confirmation=True` + `confirm_agent` | `src/tools.py`, `src/agent.py`, `app.py` |
| Interface web sem depender do Colab | Gradio local (`python app.py`) | `app.py` |
| Chaves apenas em `.env` (gitignored) | `.env` no `.gitignore`, modelo em `.env.example` | `.env.example`, `.gitignore` |
| README com problema, diagrama, ferramentas e memória | README.md com diagrama mermaid e seções dedicadas | `README.md` |

## Como Executar

```bash
# (Pré-requisito) modelos no Ollama
ollama pull qwen2.5:7b
ollama pull nomic-embed-text

# Preparar dados e indexar (uma vez)
python -m src.data_prep
python -m src.indexer

# Iniciar a interface
python app.py
```

## Como Testar

```bash
# Testes unitários do núcleo agêntico (sem LLM)
python -m pytest tests -q

# Validação dos cenários (sem LLM)
python -m eval.agent_evaluate --dry-run

# Avaliação real do agente (usa o LLM configurado)
python -m eval.agent_evaluate --limit 1
```

Na aba **Agente (U2)**, exemplos de pedidos:

- "Monte uma wishlist de até R$ 25 com jogos cooperativos relaxantes para PC."
- "Gere um relatório com 3 jogos de estratégia por turnos baratos."
- "Quais jogos de fazenda cabem em R$ 30? Não salve nada."
