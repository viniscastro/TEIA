## Projeto da 2º Unidade de TEIA

## 1. Ideia geral

Na 1º Unidade, cada equipe construiu uma aplicação em que o LLM responde: tokeniza, recupera trechos (RAG), segue um prompt bem construído e devolve um texto. Na expansão, a mesma equipe (individual ou dupla) e o mesmo problema evoluem para um sistema em que o LLM age: decide quais passos tomar, chama ferramentas, lembra do que já aconteceu, pede confirmação antes de ações com efeito e é avaliado de forma sistemática.

A pergunta que orienta o projeto é: o que a sua aplicação passa a fazer, como agente, que não fazia antes? Se a resposta for "nada", o problema pode ser ajustado para corresponder ao esperado na entrega atual. Um novo tema deve ser previamente indicado ao professor.

## 2. Requisitos

## 2.1 Núcleo obrigatório

- \* ferramentas próprias com schema (tipos e docstring, ou Pydantic), sendo pelo menos uma que age (grava, cria um arquivo, registra em uma fila, gera um rascunho, envia e-mail), e não só consulta. decisão. O LLM escolhe quais ferramentas chamar e em que ordem. No mínimo três

- \* janela ou sumarização) e justificativa da escolha. Se a aplicação da 1º Unidade tinha RAG, ele passa a ser uma ferramenta de busca que o agente decide quando usar (RAG agêntico). Memória de curto prazo com estratégia declarada (histórico completo, corte por

- \* de passos) fica visível na interface ou em arquivo de log. A trajetória de cada execução (chamadas, argumentos, resultados, número

- \* —R4. Segurança. Limite de iterações do laço, validação dos argumentos das ferramentas, nenhuma execução de código arbitrário (eval) e confirmação humana antes de qualquer ação com efeito.

- \* interface web (Gradio, Streamlit ou FastAPI), sem depender do Colab, chaves apenas em .env listado no .gitignore, e dados sintéticos ou anonimizados. da 1º Unidade: aplicação executável no EC2 ou na máquina da equipe,

## 3. Exemplos de expansão a partir dos temas da 1º Unidade

Os exemplos abaixo partem dos temas que as equipes apresentaram. Servem de referência, não de receita: a equipe deve adaptar ferramentas e dados ao seu próprio projeto.

## 4,1 Assi: da organizaçã: dê

- \* RAG sobre a Organização Acadêmica e o calendário.

- \* —Agora:um agente que resolve situações do estudante, e não só responde perguntas.

- \* calcular prazo (datas de trancamento, reposição, revisão de nota), simular situacao (frequência mínima e média para aprovação, com dados fictícios), gerar requerimento (rascunho em arquivo, com confirmação humana). buscar regulamento (o RAG da 1º Unidade), consultar calendario,


- \* Memória: perfil do estudante na sessão (curso, período, disciplinas informadas).

## 4.2 Triagem de demandas da secretaria acadêmica

- \* —Antes:classificação de mensagens por categoria e urgência.

- \* classifica, extrai os dados, consulta o status e encaminha.

- \* setor, com confirmação humana), redigir resposta. Fer consultar protocolo (SQLite com protocolos fictícios), encaminhar setor (grava na fila do classificar : extrair campos (saída estruturada validada),

## 4.3 Mapa ântico dos TCCs e proj de i:

- \* —Antes: embeddings, agrupamentos e busca semântica.

- \* —Agora:um agente de pesquisa que responde perguntas abertas e produz um relatório.

- \* Ferramentas: busca semantica, filtrar por ano ou orientador, buscar artigos (APIs gratuitas como arXiv ou OpenAlex), sugerir orientador, salvar relatorio (Markdown).

## 4,4 Extrator estruturado de editais e atas

- \* extração de campos em JSON.

- \* estudante. acompanha uma pasta de editais, extrai, valida e cruza com o perfil do

- \* Ferramentas: listar novos editais, extrair edital (Pydantic),

- verificar elegibilidade, criar lembrete (arquivo .ics, com confirmação humana), resumir ata com e resp eis.

## 4.5 Gerador e avaliador de questões

- \* de questões a partir do material de aula.

- \* tutor que acompanha o desempenho e escolhe o próximo tópico.

- \* Ferramentas: gerar questao, corrigir resposta, registrar desempenho (memória de longo prazo em SQLite), escolher proximo topico.

## 4.6 Assistente para concurso público ou ENEM

- \* e ajusta um plano de estudos.

- \* Ferramentas: buscar conteudo edital, buscar questoes (banco local), montar cronograma, registrar simulado.

- \* de acertos por assunto entre sessões.

## 4,7 Assistente de estágio e atividades complementares


- \* Ferramentas: buscar regras atividades, calcular horas (soma por categoria e limites do regulamento), verificar documentos, gerar relatorio estagio (rascunho a partir de um modelo, com confirmação humana).

- \* categorias?" de tarefa: "Tenho estes certificados, quantas horas ainda faltam e em quais

## 4,8 Assistente de editais de assistência estudantil

- \* — Ferramentas: buscar edital, verificar requisitos, calcular renda per capita (dados fictícios), gerar checklist documentos, preencher rascunho inscricao (com confirmação humana).

## 5. Códigos e materiais de referência

| Material | O Repositório da disciplina, pasta labs/6- agentes/ (fork do LangChain for Beginners) | que aproveitar |   | Notebook 01 (function calling), 02 (laço ReAct manual), 03 (create agent e rastreador | mostrar trajetoria), O4 (memória e middleware, human-in-the-loop), O5 (tarefas multietapas) e a |   |   |   |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
|   |   |   | atividade do agente de pesquisa. |   |   |   |   |   |
| microsoft/langchain-for-beginners |   |   |   |   |   |   |   |   |
|   |   |   |   |   | (servidores MCP via stdio e vários servidores) e |   |   |   |
|   | 1º Unidade) HandsOnLLM/An-lllustrated-Guide-To-Al- |   |   | Notebooks dos capítulos 4 (memória), 5 | agentic-rag-systems (ponte direta com o RAG da |   |   |   |
| Agents |   |   |   |   | (ferramentas), 6 (planejamento), 7 (avaliação) e 8 |   |   |   |
|   |   |   |   |   | (multiagente); pacote il lustrated-agents, que |   |   |   |
|   |   |   |   |   | constrói um agente do zero só com chamadas ao |   |   |   |
|   | LIM |   |   |   |   |   |   |   |
|   | HandsOnLLM/Hands-On-Large-Language- |   |   |   | Livro da 1º Unidade: cap. 7 (cadeias, memória e |   |   |   |
| Models SDK Python do MCP Google ADK |   |   |   |   | agentes ReAct) e cap. 8 (busca semântica e RAG) Criação de servidores MCP com FastMCP (trilha A) Agentes e workflows multiagente (trilhas B e D) |   |   |   |
|   | Documentação do LangChain: Agents, |   | Referência da API usada nos notebooks |   |   |   |   |   |
| Middleware e Human-in-the-loop |   |   |   |   |   |   |   |   |

## 6. Entregáveis

- \* — Repositório com README contendo: problema, diagrama da arquitetura, descrição de cada ferramenta, estratégia de memória e um vídeo do uso da ferramenta com diferentes prompts.

- \* em sala com demonstração ao vivo do projeto.


## 7. Referéncias

- GROOTENDORST, M.; ALAMMAR, J. An Illustrated Guide to Al Agents: Building Autonomous Systems with LLMs, Tools, and Memory. Sebastopol: O'Reilly Media, 2026. Caps. 1, 4,5,6,7 e 8.

- ALAMMAR, J.; GROOTENDORST, M. Hands-On Large Language Models. Sebastopol: O'Reilly Media, 2024. Caps. 7 e 8.

- MAYO, M.; NUSBAUM, N. Learning LangChain. Sebastopol: O'Reilly Media, 2025. Cap. 7 (arquiteturas multiagente) e cap. 10 (avaliagdo de trajetdrias).

- YAO, S. et al. ReAct: Synergizing Reasoning and Acting in Language Models. ICLR, 2023. Disponivel em: https://arxiv.org/abs/2210.03629.

- ANTHROPIC. Building effective agents. 2024. Disponivel em: https://www.anthropic.com/engineering/building-effective-agents.

- MICROSOFT. LangChain for Beginners. GitHub. Disponivel em: https://github.com/microsoft/langchain-for-beginners. Acesso em: 29 nov. 2026.
