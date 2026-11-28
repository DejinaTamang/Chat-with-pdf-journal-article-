# RAG with Groq

Upload a research article, journal paper, or other PDF, TXT, or Markdown document and ask questions about its content. It retrieves relevant passages and uses a Groq-hosted model to answer with numbered citations to the source file and page (when available).

## App screenshot

The app can answer questions about an uploaded journal article and show the supporting citations.

![Screenshot of the app answering a question about an uploaded journal article](screenshots/rag-app-demo.png)

## How it works

```
Documents ─► load (per PDF page) ─► chunk (overlapping word windows)
          ─► embed locally (FastEmbed) ─► vector index (saved to ./index)

Question ─► embed ─► cosine search (top-k chunks)
         ─► prompt with [1] [2] … passages ─► Groq LLM ─► answer with [n] citations
         ─► validate citations against the retrieved set
```

Groq does not offer embedding models, so search uses a free local model. Groq generates the answers.

## Project structure

```
rag_groq/
├── README.md
├── requirements.txt
├── .env.example           # copy to .env
├── .gitignore
├── pytest.ini
├── main.py                # CLI: index / ask / chat
├── app.py                 # Streamlit web UI
├── rag/
│   ├── __init__.py
│   ├── config.py          # settings from .env
│   ├── loaders.py         # PDF / TXT / MD -> segments with page numbers
│   ├── chunking.py        # overlapping word windows, never crossing pages
│   ├── embeddings.py      # FastEmbed local embeddings
│   ├── vector_store.py    # cosine-similarity index, save/load
│   ├── llm.py             # Groq client
│   ├── prompts.py         # grounded-answer prompt with citation rules
│   └── pipeline.py        # RAGPipeline: ingest, retrieve, ask
└── tests/
    └── test_rag.py        # offline tests (no key, no model download)
```

## Setup

1. **Get a Groq API key.** Sign up at https://console.groq.com, open **API Keys**, click **Create API Key**, and copy it. Check the [model pricing](https://console.groq.com/docs/models) and your account's limits before use.
2. **Create `.env`** by copying `.env.example` and setting `GROQ_API_KEY=gsk_...`.
3. **Install dependencies** in a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The first run downloads the embedding model (about 130 MB) once.

## Usage

```bash
python main.py index docs/report.pdf docs/notes.md   # build the index
python main.py ask "What were the main findings?"
python main.py chat                                    # interactive
streamlit run app.py                                   # web UI
pytest                                                 # offline tests
```

Without a `GROQ_API_KEY`, the app still works. It returns the most relevant passages with citations instead of a generated answer.

## Settings (`.env`)

| Variable        | Default                  | Meaning                                                                                                                                            |
| --------------- | ------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| `GROQ_API_KEY`  | (empty)                  | Your Groq key                                                                                                                                      |
| `GROQ_MODEL`    | `openai/gpt-oss-20b`     | Chat model ID available to your Groq account. See the [Groq model list and pricing](https://console.groq.com/docs/models) to choose another model. |
| `EMBED_MODEL`   | `BAAI/bge-small-en-v1.5` | Local embedding model                                                                                                                              |
| `CHUNK_WORDS`   | `180`                    | Words per chunk                                                                                                                                    |
| `CHUNK_OVERLAP` | `40`                     | Words shared between neighboring chunks                                                                                                            |
| `TOP_K`         | `4`                      | Passages sent to the model per question                                                                                                            |

## Python API

```python
from rag.embeddings import FastEmbedder
from rag.llm import GroqLLM
from rag.pipeline import RAGPipeline

pipe = RAGPipeline(FastEmbedder(), llm=GroqLLM())
pipe.ingest(["docs/report.pdf"])
answer = pipe.ask("What is the revenue trend?")
print(answer.text)
print(answer.cited)     # e.g. [1, 3]
print(answer.invalid)   # should be []
```

## Design notes

- **Page-aware chunks.** Each chunk keeps its file name and page number, so citations point to a real location.
- **Grounded prompt.** The model is told to answer only from the numbered passages and to say so when they don't contain the answer.
- **Citation check.** Any `[n]` the model invents is reported in `answer.invalid`.
- **Local embeddings.** Search runs on your machine, so only the final prompt goes to Groq.

## Possible extensions

- Keep chat history so follow-up questions work.
- Use hybrid search (BM25 + embeddings) for exact terms such as product codes.
- Replace the in-memory index with Chroma, FAISS or pgvector for large collections.
- Add a re-ranker to reorder the top results before generation.
