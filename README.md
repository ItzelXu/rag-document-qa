# Financial RAG — Document Q&A over an Apple 10-K

A retrieval-augmented question-answering pipeline that reads Apple's FY2025 Form 10-K PDF, indexes its text and tables with FAISS, reranks candidates with a cross-encoder, and answers grounded questions using a locally hosted Llama 3.1 model via Ollama.

## Overview

Financial filings such as 10-K and 10-Q reports are long, table-heavy, and structurally inconsistent. A reader searching for "Apple's Services net sales in 2025" has to skim across sections, footnotes, and multi-column tables. Generic PDF-to-text extraction destroys the tabular structure, which then breaks any downstream retrieval that treats every page as a paragraph.

This project addresses that problem by:

- Extracting **text and tables separately** with `pdfplumber` so tables keep their row/column relationships
- Attaching **page number, section title, and chunk type** as metadata so answers can be traced back to the source
- Using a two-stage retrieval — **FAISS dense search + Cross-Encoder rerank** — to keep both recall and precision on financial-domain wording
- Running the LLM **locally through Ollama** so no document contents leave the machine

The final Gradio interface lets a user drop in any financial PDF and ask questions about it interactively.

## Key features

- **Table-aware ingestion.** Each detected table is stored as a single chunk with the surrounding page text appended, which recovers rows that `pdfplumber` sometimes misses on complex layouts.
- **Section-title metadata.** A regex heuristic recognises SEC-style headings (`Item 7.`, `Note 2 -`, `Part II`, numbered sub-sections) and tags each chunk with its owning section.
- **Metadata filtering.** Retrieval can be scoped to table chunks only, which materially improves numeric fact extraction.
- **Cross-encoder reranking.** After a broad FAISS recall (`k=15`), a `cross-encoder/ms-marco-MiniLM-L-6-v2` model rescores the query–chunk pairs and keeps the top 6.
- **Grounded prompting.** The prompt forbids outside knowledge, requires the model to compare rows for ranking questions, and instructs it to declare when the context is incomplete rather than guess.
- **Local, private inference.** All generation runs through Ollama (`llama3.1:8b`); no cloud API keys required.
- **Interactive Gradio UI** for uploading a new PDF and asking questions against a live-rebuilt index.

## System architecture

```mermaid
flowchart LR
    A[PDF Document] --> B[pdfplumber<br/>Extract text + tables]
    B --> C{Chunk type}
    C -->|Text pages| D[RecursiveCharacter<br/>chunk=900, overlap=100]
    C -->|Tables| E[Keep table intact<br/>+ full page context]
    D --> F[MiniLM-L6-v2<br/>Embeddings]
    E --> F
    F --> G[(FAISS<br/>Vector Store)]

    Q[User Question] --> H[FAISS similarity<br/>top-k = 15]
    G --> H
    H --> I[Cross-Encoder Rerank<br/>ms-marco-MiniLM-L-6-v2]
    I --> J[Top-6 chunks<br/>as context]
    J --> K[Ollama<br/>llama3.1:8b]
    Q --> K
    K --> L[Grounded Answer<br/>with page + section]
```

## Tech stack

**Language.** Python 3.10+ in a Jupyter notebook.

**LLM.** `llama3.1:8b` served locally by Ollama, called through `langchain-ollama`, temperature 0.

**Retrieval layer.**
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2` via `langchain-huggingface`
- Vector store: FAISS in-memory (`faiss-cpu`)
- Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2` via `sentence-transformers`

**Framework.** LangChain (`langchain-core`, `langchain-community`, `langchain-text-splitters`) for the retriever-prompt-LLM chain (LCEL).

**Data processing.** `pdfplumber` for text and table extraction, `RecursiveCharacterTextSplitter` (`chunk_size=900`, `chunk_overlap=100`) for text chunking, `pandas` for eval tables.

**UI.** Gradio Blocks with PDF upload and dynamic index rebuild.

## Demo

The primary demo lives in [`notebooks/financial_rag.ipynb`](notebooks/financial_rag.ipynb). The Gradio UI is shown below.

![Gradio demo](docs/assets/gradio_demo.png)

### Example: table-based fact extraction

**Question:** *What were Apple's total net sales in 2025?*

**Retrieved context (excerpt):**

> Page 32 — CONSOLIDATED STATEMENTS OF OPERATIONS
> Years ended September 27, 2025 · September 28, 2024 · September 30, 2023
> Products $ 307,003 $ 294,866 $ 298,085
> Services 109,158 96,169 85,200
> **Total net sales 416,161 391,035 383,285**

**Answer:**

> According to the provided context, Apple's total net sales in 2025 were $416,161 million. This information can be found on page 32 of the document under the "CONSOLIDATED STATEMENTS OF OPERATIONS" section.

### Example: cross-category comparison (needs rerank)

**Question:** *Which product or service category had the highest net sales in 2025?*

Without the cross-encoder rerank, the baseline retrieval surfaces a geographic segment table and the model responds with a *region* rather than a *product*. After reranking, the "Products and Services Performance" table (page 26) is promoted to rank 1 and the answer becomes correct:

> Based on the provided context, the product or service category with the highest net sales in 2025 is: iPhone ($209,586).

## How it works

1. **Load the PDF.** `pdfplumber` iterates over pages, extracts full page text, and separately extracts every detected table.
2. **Tag with metadata.** A regex heuristic finds the owning section title (`Item 7.`, `Note 2 -`, etc.); each `Document` carries `source`, `page`, `section`, `type` (`text` or `table`), and `table_number`.
3. **Chunk.** Text pages are split with `RecursiveCharacterTextSplitter(chunk_size=900, overlap=100)`. Tables are **not** split — each table chunk includes the extracted rows *and* the full page text, so downstream retrieval sees both the numeric grid and its natural-language context.
4. **Index.** All chunks (401 in the Apple 10-K case: 362 text + 39 table) are embedded with MiniLM-L6-v2 and stored in FAISS.
5. **Retrieve.** For each query, FAISS returns the top 15 chunks. A metadata filter can restrict retrieval to table chunks when the question is numeric.
6. **Rerank.** A cross-encoder reads each (query, chunk) pair and produces a relevance score; the top 6 are kept.
7. **Generate.** The formatted context (with `[Page, Section, Type]` headers) is passed to `llama3.1:8b` under a strict grounding prompt.

## Installation and setup

**1. Install Ollama and pull the model:**

```bash
# https://ollama.com/download
ollama pull llama3.1:8b
```

**2. Create a Python environment and install dependencies:**

```bash
python -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`faiss-cpu` is included by default. If you want GPU embeddings, install `faiss-gpu` and change the embedding config to `model_kwargs={"device": "cuda"}`.

**3. Launch the notebook:**

```bash
jupyter notebook notebooks/financial_rag.ipynb
```

The Apple 10-K PDF used in the notebook is at `data/APPL_10-K-2025-As-Filed.pdf`.

## Usage

Run the cells in order. The last section starts a Gradio app on `http://127.0.0.1:7860` where you can:

1. Upload any financial PDF
2. Click **Replace Knowledge Base** to rebuild the FAISS index for the new document
3. Ask questions in natural language

The chain is a small LCEL composition — you can also call it directly:

```python
rag_chain.invoke("What were Apple's Services net sales in 2025?")
```

## Results

Evaluation on three question types against the Apple 10-K, comparing baseline retrieval to retrieval + cross-encoder rerank:

| Question type | Example | Baseline | + Rerank |
|---|---|---|---|
| Table fact extraction | *Total net sales in 2025?* | Correct | Correct |
| Table category comparison | *Which category had the highest net sales?* | Incorrect (returned a segment total) | Correct (iPhone $209,586M) |
| Contextual explanation | *Why did Services net sales increase in 2025?* | Partial (model refused despite factors being in context) | Partial |

Correctness was checked manually against the source pages. The main observation is:

- **Reranking mostly helps ranking-style questions.** For simple fact lookups the base retriever is already sufficient.
- **Query wording can matter more than prompt engineering.** For the "Why…?" question the model treated it as a request for deep causal reasoning and refused; rewording it as *"According to the document, what factors caused …"* produced the correct answer without any pipeline change. This is a useful failure mode to document for financial RAG systems.

## Project structure

```
rag-document-qa/
├── notebooks/
│   └── financial_rag.ipynb         # end-to-end pipeline + evaluation + Gradio UI
├── data/
│   ├── APPL_10-K-2025-As-Filed.pdf # Apple FY2025 10-K (public SEC filing)
│   └── XYZ_Systems_Financial_Report.txt
├── docs/
│   └── assets/
│       ├── architecture.mmd
│       └── gradio_demo.png
├── requirements.txt
└── README.md
```

## Limitations

- **Table parsing is fragile.** `pdfplumber` sometimes drops rows or splits cells in multi-header financial tables. The mitigation (keeping the whole page text alongside the table) recovers most cases but is not a substitute for layout-aware OCR.
- **In-memory FAISS.** The index is rebuilt on every notebook run and lives in RAM only. No persistence layer, no incremental indexing.
- **Single-doc retrieval.** The pipeline is designed for one PDF at a time; the Gradio "Replace Knowledge Base" button reinitialises the index rather than merging documents.
- **Local model tradeoffs.** `llama3.1:8b` was chosen for privacy and cost. On multi-step comparisons it occasionally overrules the retrieved context with a hedge ("the document does not provide enough information"); this is a known conservatism of the 8B tier.
- **Manual evaluation only.** Three hand-labelled questions. No RAGAS / TruLens automated scoring yet.

## Future improvements

- Persist FAISS to disk and support incremental indexing across multiple PDFs
- Add a hybrid BM25 + dense retriever (BM25 helps with years and exact financial labels)
- Try a layout-aware extractor (Camelot, or a vision-language model) for the tables that `pdfplumber` mangles
- Score answers automatically with RAGAS or TruLens
- Optional larger local model (Llama 3.3 70B via Ollama) for the explanation-style questions

## Author

Itzel Xu — [itzel.xu@sjsu.edu](mailto:itzel.xu@sjsu.edu)

Built as an individual project for CMPE 259 (Graduate NLP), San José State University.

The `APPL_10-K-2025-As-Filed.pdf` in `data/` is Apple Inc.'s public SEC filing and is included solely as a reproducible test document.
