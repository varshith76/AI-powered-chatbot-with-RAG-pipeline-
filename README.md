# AI Chatbot — Document Q&A with RAG

A full-stack Retrieval-Augmented Generation (RAG) chatbot: upload a document
(`.txt` / `.pdf` / `.docx`) and ask questions answered only from its content.
Built as an end-to-end demonstration of an ML/AI engineering stack — from
classical ML and deep learning through NLP, RAG, and MLOps.

## What it actually demonstrates

| Area | Where |
|---|---|
| **Classification (ensemble)** | `app/models/intent_classifier.py` — scikit-learn `VotingClassifier` (RandomForest + LogisticRegression) classifying query intent |
| **Deep learning (Keras/TensorFlow)** | `app/models/keras_doc_classifier.py` — a Keras `Sequential` network tagging uploaded documents by type |
| **NLP / Tokenization / Embeddings / NER** | `app/nlp/` — tokenization utilities, TF-IDF and HuggingFace sentence-transformer embeddings, NER (regex tier + optional NLTK statistical tier) |
| **RAG pipeline** | `app/rag/` — chunking, vector store (NumPy / FAISS), retriever, generator (extractive default + HuggingFace `transformers` generation backend), pipeline orchestration |
| **HuggingFace Transformers / PyTorch** | `app/nlp/embeddings.py`, `app/rag/generator.py` — pluggable backends (off by default for zero-setup local dev, one config flag to enable) |
| **ETL pipeline** | `app/etl/` — extract (PDF/DOCX/TXT) → transform (clean, chunk, classify) → load (MySQL/SQLite via SQLAlchemy) |
| **REST API / Flask** | `app/api/routes.py` — `/upload`, `/chat`, `/history`, `/documents`, `/health` |
| **SQL / MySQL** | `sql/schema.sql`, `app/models/db_models.py` — documents, chunks, chat sessions, chat messages |
| **MLOps: Docker, CI/CD, Git** | `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml` |
| **Matplotlib / evaluation** | `scripts/evaluate_models.py` — 5-fold cross-validated classification report + confusion matrix |

## Why two ML classifiers?

They're deliberately separate, each showcasing a different part of the stack:
- **Intent classifier** (scikit-learn ensemble) — routes the user's *question*
  ("is this a factual question, a summary request, a comparison, or just a
  greeting?"). Fast, interpretable, no GPU needed.
- **Document-type classifier** (Keras/TensorFlow) — tags the *uploaded
  document* itself (resume, contract, report, manual, article) so the
  chatbot could apply type-specific behavior later.

Both ship with small synthetic training sets — enough to be genuinely
functional and testable, with a clear path to swap in real labeled data
(see "Honest limitations" below).

## Architecture

```
 Browser (templates/index.html, static/js/chat.js)
        │ fetch()
        ▼
 Flask REST API (app/api/routes.py)
        │
        ├── Upload  → ETL pipeline (app/etl) → Keras doc-type tag → MySQL/SQLite
        │
        └── Chat    → Intent classifier (scikit-learn ensemble)
                     → NER (regex / NLTK)
                     → Retriever (embeddings + vector store) ── RAG ──┐
                     → Generator (extractive, or HF transformers)     │
                     → MySQL/SQLite (chat history)                    │
                                                                       ▼
                                                          Indexed document chunks
```

## Quick start (local, zero setup)

The defaults (`EMBEDDING_BACKEND=tfidf`, `GENERATION_BACKEND=extractive`,
`DB_BACKEND=sqlite`) run with no external services and no model downloads —
good for a first run or for CI.

```bash
python -m venv venv && source venv/bin/activate   # or venv\Scripts\activate on Windows
pip install -r requirements.txt
cp .env.example .env
python main.py
```

Open http://localhost:5000, upload a document (try the sample at
`data/sample_docs/company_handbook.txt`), and start asking questions.

## Running with Docker + MySQL

```bash
docker-compose up --build
```

This starts a MySQL 8 container (schema auto-loaded from `sql/schema.sql`)
and the Flask app, wired together via `DB_BACKEND=mysql` in
`docker-compose.yml`. Visit http://localhost:5000.

## Enabling the deep-learning backends

By default the app runs on lightweight, fully-offline backends so it works
immediately with no internet access for model downloads. To use the "real"
deep-learning components, install the full dependency set and flip these
flags in `.env`:

```bash
EMBEDDING_BACKEND=sentence-transformers   # dense semantic embeddings (HuggingFace)
GENERATION_BACKEND=huggingface            # abstractive answer generation (flan-t5)
```

The first run downloads model weights from HuggingFace, so it needs internet
access. The Keras document-type classifier and the optional NLTK NER tier
train/download automatically on first use (`scripts/train_keras_classifier.py`,
`scripts/setup_nltk.py`).

## Tests & evaluation

```bash
pytest tests/ -v                      # 15 tests: chunking, retrieval, RAG pipeline, NLP, API
python scripts/evaluate_models.py     # 5-fold CV classification report + confusion matrix
flake8 app main.py --max-line-length=110 --extend-ignore=E203,W503
```

GitHub Actions (`.github/workflows/ci.yml`) runs lint + tests + a Docker
build on every push/PR to `main`.

## Project layout

```
app/
  api/        Flask blueprint (routes)
  etl/        document ingestion + ETL orchestration
  models/     intent_classifier.py (sklearn ensemble), keras_doc_classifier.py
              (TensorFlow/Keras), db_models.py (SQLAlchemy)
  nlp/        tokenizer, embeddings, NER
  rag/        chunking, vector_store, retriever, generator, pipeline
  utils/      logging
scripts/      training, evaluation, bulk ingest, NLTK setup
sql/          raw MySQL schema reference
tests/        pytest suite
templates/, static/   chat UI (HTML/CSS/JS)
```

## Honest limitations (worth knowing before a demo / interview)

- Both classifiers are trained on small synthetic example sets bundled in
  the code, not real user data. They generalize reasonably (see
  `scripts/evaluation_output/classification_report.txt`) but are meant as a
  demonstration of the *pipeline*, not a production-accuracy model. Swapping
  in real labeled query/document logs is a drop-in change (same training
  function signature).
- The default `extractive` generation backend returns the best-matching
  chunk rather than a fluent generated answer — this keeps the demo
  dependency-free. Setting `GENERATION_BACKEND=huggingface` turns on real
  abstractive generation via a HuggingFace seq2seq model.
- The vector store is in-memory (rebuilt from the DB at first use per
  process) — fine for a demo/portfolio scale; a real deployment would
  persist embeddings (e.g. in FAISS-on-disk or a vector DB).
