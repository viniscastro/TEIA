# Sistema de Wishlist — Desenho

Data: 2026-12-18 · Status: **aprovado** pelo usuário (adição/remoção sem confirmação; `listar_wishlist` incluída; preço em dólar; seletor na aba "Recomendar")

## Intenção

O usuário recebe recomendações de jogos (aba "Recomendar" e conversa com o agente) e quer
**guardar os que gostou numa lista pessoal que cresce com o tempo**, com link direto para a
página do jogo na loja da Steam. Quer controlar essa lista de três formas:

1. **Pela conversa com o agente**: "coloque *tal jogo* na minha wishlist" e "tire *tal jogo* da
   minha wishlist".
2. **Pela interface**, manualmente: adicionar e remover sem falar com o agente.
3. **Vendo a lista** numa aba própria, "Minha Wishlist", com os links da Steam.

## Objetivos

- Lista **única e persistente** (sobrevive a reiniciar o app), sem duplicatas.
- Adicionar e remover por conversa **sem pedir confirmação** (pedido explícito do usuário,
  e é reversível na aba).
- Cada jogo guardado mostra nome, preço, tags e link `https://store.steampowered.com/app/<id>`.
- Funcionar bem com modelo local pequeno: o modelo diz o **nome** do jogo; o **código** descobre o `app_id`.

## Não objetivos

- Sincronizar com a wishlist real da conta Steam (a Steam não oferece escrita pública para isso).
- Várias listas, várias pessoas/contas, notas, ordenação manual, alerta de preço.
- Mexer no `salvar_wishlist` / `gerar_relatorio` atuais (continuam como exportação com confirmação).

## Anti-objetivos (seria falha mesmo "funcionando")

- Adicionar o jogo errado em silêncio quando o nome é ambíguo (deve perguntar qual).
- O agente dizer "adicionei" sem a ferramenta ter rodado.
- Perder a lista por arquivo corrompido ou escrita interrompida.

## Estado atual (o que o código já faz)

- `src/storage.py`: `steam_url(app_id)` e `write_wishlist` (gera 3 arquivos novos por pedido; é exportação).
- `src/agent.py`: `_required_effect` força `salvar_wishlist` (com confirmação) para **qualquer** mensagem com
  "wishlist" ou "lista de desejos". Isso colide com "coloque X na minha wishlist".
- `src/agent.py`: `executed_calls` bloqueia a mesma ferramenta com os mesmos argumentos na sessão. Isso
  bloquearia "adicionar X → remover X → adicionar X".
- Memória do agente guarda só texto de observações numa janela deslizante; não há lista estruturada de jogos recomendados.
- `app.py`: cards da aba "Recomendar" são HTML estático (sem seleção); o catálogo fica em `data/processed/games.parquet`
  (8.000 jogos), já carregado por `src/tools.py::_catalog()`.
- `config.WISHLIST_DIR` (`data/wishlists/`) já existe e está no `.gitignore`.

## Abordagens consideradas

| | Abordagem | Resultado |
|---|---|---|
| **A** | Módulo de lista próprio + ferramentas novas do agente (`adicionar_wishlist`, `remover_wishlist`, `listar_wishlist`) + aba nova | **Escolhida pelo usuário.** Uma única fonte de verdade; o modelo só diz nomes. Mais código novo. |
| B | Adaptar `salvar_wishlist` para mesclar numa lista única | Descartada: mistura exportação com lista viva, mantém confirmação a cada adição, e quebra testes/cenários de avaliação que esperam o comportamento atual. |
| C | A + atalho por regras antes do LLM | Não incluída agora; o roteamento por regras de A (abaixo) já cobre o ponto frágil. Pode vir depois. |

## Desenho

### 1. Armazenamento — `src/wishlist.py` (novo)

- Arquivo `config.WISHLIST_DIR / "minha_wishlist.json"`:
  `{"versao": 1, "jogos": [{"app_id", "name", "price", "tags", "steam_url", "added_at"}]}`.
- Funções: `load()`, `add(game) -> "added" | "already"`, `remove(app_id) -> bool`, `contains(app_id)`.
- Escrita **atômica** (arquivo temporário + `os.replace`) e um `threading.Lock` (o Gradio atende requisições em threads).
- Caminho validado com o mesmo `_safe_path` do `storage.py`.
- Arquivo corrompido: renomear para `minha_wishlist.json.corrompido-<timestamp>`, avisar no log e começar vazio (nunca apagar).
- `steam_url` reaproveitado de `src/storage.py`. Nomes sempre passam por `html.escape` ao virar HTML.

### 2. Resolução de nome → jogo (no código, não no modelo)

`resolve_game(consulta, dicas=None)` em `src/wishlist.py` (usa o catálogo de `src/tools.py`):

1. `consulta` numérica → `app_id` direto.
2. Nome normalizado (minúsculas, sem acento, sem pontuação) **igual** → esse jogo.
3. Senão, similaridade (`difflib` e/ou "contém") sobre os 8.000 nomes; jogos de `dicas` (os recomendados na sessão)
   ganham prioridade de desempate.
4. Resultado: **um jogo claro**, **ambíguo** (vários próximos → devolve até 5 candidatos para o agente perguntar) ou
   **não encontrado**. Limiares de similaridade ficam a critério de quem implementar, validados pelos testes abaixo.
5. Remoção resolve **dentro da wishlist** (não do catálogo): "tire Farm Together" só considera jogos que já estão lá.

### 3. Ferramentas do agente (`src/tools.py`)

| Ferramenta | Argumentos | Confirmação | Efeito |
|---|---|---|---|
| `adicionar_wishlist` | `jogo: str` (nome ou app_id) | **não** | grava na lista; responde "adicionado" / "já estava" / ambíguo + candidatos / não encontrado |
| `remover_wishlist` | `jogo: str` | **não** | remove da lista; responde "removido" / "não está na lista" / ambíguo + candidatos |
| `listar_wishlist` | — | não | devolve a lista atual (nome, preço, link) |

- O agente passa a essas ferramentas os jogos que **ele mesmo mostrou na sessão** (resultados de `buscar_jogos` e
  `jogos_parecidos`) como `dicas`. O mecanismo exato fica a critério do implementador, desde que as assinaturas
  das ferramentas existentes não mudem.
- `describe_tools()` já lista as ferramentas novas no prompt automaticamente.

### 4. Roteamento e prompt do agente (`src/agent.py`, `src/prompts/agent_system.txt`)

- `_required_effect`: mensagens de **adicionar/remover** (verbos como coloque, adicione, ponha, inclua, guarde ·
  tire, remova, retire, exclua · + "wishlist"/"lista de desejos") **não** forçam mais `salvar_wishlist`.
  "Monte/crie/gere/salve uma wishlist" continua como exportação, igual hoje.
- `executed_calls`: ferramentas da wishlist ficam **fora** dessa trava (o estado muda entre as chamadas).
  A proteção contra loop continua pelo limite de passos.
- Prompt: novos procedimentos "ADICIONAR À MINHA WISHLIST" e "REMOVER DA MINHA WISHLIST" (chamar a ferramenta,
  depois `final_answer` com o resultado; nunca dizer que adicionou/removeu antes de chamar; se vier ambíguo,
  perguntar qual dos candidatos). Diferença explícita entre "minha wishlist" (lista viva) e "monte uma wishlist" (exportar).

### 5. Interface (`app.py`)

- **Aba "Minha Wishlist"** (nova): lista em HTML (nome como link para a Steam em nova aba, preço, tags, data de adição),
  contador de itens, mensagem de lista vazia.
  - *Remover:* dropdown com os jogos da lista + botão "Remover".
  - *Adicionar manualmente:* caixa "Buscar jogo por nome" → dropdown com até 10 resultados → botão "Adicionar".
  - Atualiza ao abrir a aba, após cada adição/remoção e após cada resposta do agente.
- **Aba "Recomendar"**: abaixo dos cards, dropdown com os jogos recomendados na última busca + botão
  "Adicionar à wishlist" + linha de status ("Adicionado: …" / "Já estava na wishlist").
- Mensagens de erro vão para o status da própria aba, nunca para exceção na tela.

## Testes

Novo `tests/test_wishlist.py` (usa `tmp_path` e `monkeypatch` em `config.WISHLIST_DIR`, como `tests/test_agent_unit.py`):

- Armazenamento: adicionar, duplicata, remover, persistência entre `load()`, arquivo corrompido, caminho seguro.
- Resolução: por id, nome exato, sem acento/maiúsculas, nome parcial, ambíguo, não encontrado, prioridade das dicas.
- Ferramentas: validação de argumentos e resultados dos três casos de cada ferramenta.
- Agente (LLM simulado, padrão do arquivo existente): "coloque X na minha wishlist" chama `adicionar_wishlist` **sem** pedir
  confirmação; "monte uma wishlist…" continua pedindo confirmação; adicionar → remover → adicionar o mesmo jogo funciona.
- Os testes existentes (`python -m pytest tests -q`) continuam passando.
- Verificação manual no app (Ollama real): fluxo completo pelo chat e pelas abas.

## Decisões minhas (podem ser trocadas)

- Adição/remoção por conversa **sem confirmação** (usuário pediu a funcionalidade; é reversível). O `salvar_wishlist` mantém confirmação.
- Ferramenta extra `listar_wishlist` (para "o que tem na minha wishlist?").
- Seletor "Adicionar à wishlist" também na aba "Recomendar" (o pedido original falava em escolher entre os recomendados).
- Preço exibido em dólar (`$`), como o app já faz hoje.
- Arquivo em `data/wishlists/`, ignorado pelo git (dados pessoais do usuário).

## Fica a critério de quem implementa

Limiares da busca por similaridade; texto exato das mensagens; formato visual da lista; como as `dicas` chegam às ferramentas.
