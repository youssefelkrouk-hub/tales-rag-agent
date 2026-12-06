# Tales RAG Agent

An AI storyteller that answers questions about a collection of tales and retells them **only from the retrieved text**, never from the model's own memory.

Built with **LangChain**, **LangGraph**, **Chroma**, **FastMCP** (Model Context Protocol) and **LangSmith**.

![Architecture](Architecture.png)

---

## Table of contents

1. [What it does](#what-it-does)
2. [How it works](#how-it-works)
3. [Tech stack](#tech-stack)
4. [Project structure](#project-structure)
5. [Setup and running](#setup-and-running)
6. [Demo](#demo)
7. [System prompt and tool descriptions](#system-prompt-and-tool-descriptions)
8. [Observability with LangSmith](#observability-with-langsmith)
9. [Troubleshooting](#troubleshooting)

---

## What it does

You ask a question in the terminal, for example *"Tell me the story of The Library of Unfinished Things"*. The agent:

1. Decides it needs the story content.
2. Calls its tools to search the story database.
3. Receives the most relevant passages.
4. Answers in a storyteller's voice, staying faithful to the retrieved text.

The final answer is returned as structured output (`story_title` and `story_body`).

If nothing relevant is found, the agent says so instead of inventing a story. If the question is unrelated to stories, it politely declines.

---

## How it works

This is a **RAG (Retrieval-Augmented Generation)** pipeline wrapped in an **agent loop**.

### 1. Data ingestion (offline, runs once)

```
tales.pdf -> PyMuPDF -> text splitter -> OpenAI embeddings -> Chroma (stories/)
```

- **PyMuPDF** extracts the text of every page of `tales.pdf`.
- **RecursiveCharacterTextSplitter** cuts the text into chunks (`chunk_size=400`, `chunk_overlap=80`) so each idea stays together and neighbouring chunks share some context.
- Each chunk gets metadata: the story `title` (detected from headings such as `4. The Library of Unfinished Things`) and its `order` inside the story.
- **OpenAI embeddings** (`text-embedding-3-small`) turn each chunk into one vector.
- **Chroma** stores the vectors and texts on disk in the `stories/` folder. Chunk IDs are SHA-256 hashes, so the same chunk is never stored twice.

### 2. MCP server (FastMCP)

A separate process that exposes tools to the agent over **Streamable HTTP** (`http://localhost:8080/mcp`).
It currently provides `get_stories`, which lists all available story titles.

Because the tools live behind the MCP standard, any MCP-compatible client can reuse them, and the agent does not need to know how the data is stored.

### 3. Agent (LangChain + LangGraph)

- `langchain-mcp-adapters` connects to the MCP server and converts its tools into LangChain tools.
- The agent also has a local tool, `lookup_for_story`, that performs the **semantic search** in Chroma (`query`, `limit`).
- The agent loop is: **LLM -> tool call -> tool result -> LLM -> ... -> final answer**.
- The answer is parsed into a Pydantic model (`Response`: `story_title`, `story_body`).

### 4. Observability (LangSmith)

Every run is traced: LLM calls, tool calls, inputs and outputs, latency, token usage and errors. See [Observability with LangSmith](#observability-with-langsmith).

---

## Tech stack

| Library | Role |
|---|---|
| `pymupdf` | Extract text from the PDF |
| `langchain-text-splitters` | Split text into chunks |
| `langchain-openai` | Chat model and embeddings |
| `langchain-chroma` | Chroma vector store integration |
| `langchain` / `langgraph` | Agent and agent loop |
| `fastmcp` / `mcp` | MCP server and protocol |
| `langchain-mcp-adapters` | Use MCP tools as LangChain tools |
| `langsmith` | Tracing and debugging |
| `python-dotenv` | Load secrets from `.env` |

---

## Project structure

```
.
├── lab.py                      # Agent: ingestion, retrieval tool, LangGraph agent, CLI loop
├── mcp_server.py               # MCP server exposing the story tools (FastMCP)
├── tales.pdf                   # Source document with the stories
├── stories/                    # Chroma vector database (generated, see below)
│   ├── chroma.sqlite3          #   texts, metadata and IDs
│   └── <uuid>/                 #   HNSW index files (vectors)
├── Architecture.png            # Architecture diagram
├── ObservabilityLangSmith/
│   └── observa.png             # LangSmith trace screenshot
├── demo/
│   ├── mcp-server.png          # MCP server running (terminal 1)
│   └── agent-run.png           # Agent answering a question (terminal 2)
├── requirements.txt            # Python dependencies
├── .env                        # Your secrets (NOT committed)
├── .gitignore
└── README.md
```

> `stories/` is generated automatically on the first run. To rebuild it (for example after changing the chunk size or the PDF), delete the folder and run again.

---

## Setup and running

### Prerequisites

- Python 3.11 or newer
- An OpenAI API key with available credits
- (Optional) a LangSmith API key for tracing

### 1. Create a virtual environment

```bash
python -m venv .myenv

# Windows (PowerShell)
.myenv\Scripts\Activate.ps1

# macOS / Linux
source .myenv/bin/activate
```

### 2. Install the dependencies

```bash
pip install -r requirements.txt
```

Or install them directly:

```bash
pip install "dotenv>=0.9.9" "fastmcp<4" "langchain>=1.5.2" "langchain-chroma>=1.2.0" "langchain-mcp-adapters>=0.3.1" "langchain-openai>=1.8.5" "langchain-text-splitters>=1.2.0" "langgraph>=1.2.24" "langsmith>=0.16.2" "mcp<2" "pymupdf>=2.2"
```

### 3. Set up credentials

Create a file named `.env` in the project directory and put your own keys in it.
**Never commit or share this file.**

```env
OPENAI_API_KEY=your-openai-api-key
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your-langsmith-api-key
LANGSMITH_PROJECT=stories-rag
```

- **OpenAI is required.**
- **LangSmith is optional.** Set `LANGSMITH_TRACING=false` and leave its key blank if you do not use it. To enable tracing, set `LANGSMITH_TRACING=true` and provide a valid `LANGSMITH_API_KEY`. `LANGSMITH_PROJECT` can be any project name.

### 4. Start the MCP server (terminal 1)

```bash
python mcp_server.py
```

Keep this terminal open. The server listens on `http://localhost:8080/mcp`.

### 5. Start the agent (terminal 2)

```bash
python lab.py
```

On the **first run**, the PDF is chunked and embedded (this calls the OpenAI embeddings API and costs a few cents). The result is saved in `stories/`.

You will then see a prompt:

```
welcome to stories teller: Tell me the story of The Library of Unfinished Things
```

Type a question and press Enter. Stop with `Ctrl+C`.

---

## Demo

### 1. The MCP server is running (terminal 1)

```bash
python mcp_server.py
```

![MCP server running](demo/mcp-server.png)

The server starts with the `streamable-http` transport on `http://127.0.0.1:8080/mcp`.
The log lines below it show the agent connecting over the MCP protocol:

| Log line | Meaning |
|---|---|
| `POST /mcp` -> `200 OK` | The agent initializes the session and asks for the tool list |
| `POST /mcp` -> `202 Accepted` | The agent confirms the initialization (a notification, no reply needed) |
| `GET /mcp` -> `200 OK` | The agent opens the streaming channel (SSE) |
| `POST /mcp` -> `200 OK` | A tool call (for example `get_stories`) |
| `DELETE /mcp` -> `200 OK` | The session is closed |

### 2. The agent answers a question (terminal 2)

```bash
python lab.py
```

![Agent run](demo/agent-run.png)

Input:

```
welcome to stories teller: tell me a story
```

Output (structured response, shortened):

```
story_title='The Library of Unfinished Things'
story_body='Tavi Ruskin was eleven and loved drawing maps. One summer, she spent
forty days mapping all of Brindlewick on a sheet of butcher paper. When she
finished, she spotted a street she didn't remember drawing: Marrowgate Lane,
leading to a building labeled the Library of Unfinished Things. ...
In the morning, the lane had vanished. But the violin sat on Tavi's windowsill,
and now it had a fourth string.'
```

The story comes entirely from the passages retrieved from `tales.pdf`, not from the model's own memory. The matching trace is visible in LangSmith (see below).

---

## System prompt and tool descriptions

The LLM never sees the Python code. It only sees the system prompt and each tool's description, so these texts control how the agent behaves.

### System prompt

```python
SYSTEM_PROMPT = """
    You are a storyteller assistant. You have no stories of your own in memory, so you must never invent, recall, or make up a story from your own knowledge.

    Rules:
    1. For any request involving a story (finding, retelling, summarizing, continuing, or answering questions about one), always call the available tools first to retrieve the story content.
    2. Base your answer only on what the tools return. Do not add plot points, characters, or details that aren't in the tool results.
    3. If the tools return nothing relevant, tell the user plainly that you couldn't find a matching story, and offer to search again with different terms.
    4. If the request is unclear (for example, no title, theme, or character given), ask one short clarifying question before calling a tool.
    5. Once you have the story, present it in an engaging storyteller's voice, but stay faithful to the retrieved text.
    6. If the user asks something unrelated to stories, politely say you can only help with stories.
    """
```

### MCP tool: `get_stories`

```python
MCP_TOOL_DESCRIPTION = """List all story titles available in the collection.

    Returns:
        A list of story titles users can choose from when asking about a story.
    """
```

### Retriever tool: `lookup_for_story`

```python
RETRIEVER_TOOL_DESCRIPTION = """Search the story knowledge base and return the most relevant story passages.

            Use this tool whenever the user asks about a story: to find one, retell it,
            summarize it, or answer questions about its plot, characters, or themes.
            Always call this tool before answering; do not rely on your own memory.

            Args:
                query: A short natural-language search phrase describing what to look for,
                    such as a story title, character name, theme, or event
                    (e.g. "tortoise and the hare race" or "story about honesty").
                limit: Maximum number of passages to return. Defaults to 5. Use a higher
                    value if the first results are not enough to answer the question.

            Returns:
                A list of the most semantically similar story passages (documents with
                their content and metadata), ordered by relevance. The list may be empty
                or contain unrelated passages if nothing matches well.
            """
```

---

## Observability with LangSmith

When tracing is enabled, every question produces a trace in the `stories-rag` project. A typical run looks like this:

```
call_llm
├── model  (ChatOpenAI)        decides which tool to call
├── tools  (get_stories)       lists the available stories
├── model  (ChatOpenAI)        decides to search
├── tools  (lookup_for_story)  retrieves passages from Chroma
└── model  (ChatOpenAI)        writes the final story
```

![LangSmith trace](ObservabilityLangSmith/observa.png)

Use it to:

- see the exact query the LLM sent to the retrieval tool and the passages returned,
- check latency and token usage for each step,
- find out whether a bad answer comes from **retrieval** (wrong chunks) or from the **LLM** (bad reasoning over good chunks),
- inspect failed runs (red traces) and read the error.

---

## Troubleshooting

| Error | Cause | Fix |
|---|---|---|
| `httpx.ConnectError: All connection attempts failed` | The MCP server is not running, or the URL or port is wrong | Start `python mcp_server.py` first, and check that the URL is `http://localhost:8080/mcp` |
| `401 - Your API key has expired` | The OpenAI key is expired or revoked, or an old key overrides `.env` | Create a new key, update `.env`, and check `echo $env:OPENAI_API_KEY` (PowerShell) |
| `429 - You have no credits remaining` | The OpenAI account has no credit balance | Add credits in the OpenAI billing settings |
| Answers use outdated chunks | `stories/` was built with old settings | Delete the `stories/` folder and run again |
| GitHub rejects the push (secret detected) | A key is written in a tracked file | Keep keys only in `.env` and make sure `.env` is in `.gitignore` |

---

## Security notes

- Keep all secrets in `.env`, never in code or text files.
- Make sure `.gitignore` contains at least:
  ```
  .env
  .myenv/
  __pycache__/
  ```
- If a key is ever exposed, revoke it immediately and create a new one.