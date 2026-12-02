# ClauseLens — Contract & Policy Clause Analyzer

**ClauseLens** is an **NLP-first** contract and privacy-policy analyzer where **~90% of the intelligence runs via classic and statistical NLP**, and **~10% uses a strictly bounded GenAI step** solely to translate pre-extracted risk findings into plain-English takeaways.

## Architecture: Classic NLP (~90%) vs. Bounded GenAI (~10%)

```text
Document (.txt / .md / .docx / .pdf)
  │
  ├─► [Classic NLP ~90%] Structural Clause & Sentence Segmentation (Regex + spaCy sentencizer)
  ├─► [Classic NLP]      Named Entity Recognition & Pattern Extraction (spaCy NER + deadlines/caps/defined terms)
  ├─► [Classic NLP]      Deontic Modality & Negation Parser (spaCy dependency tree: OBLIGATION/PROHIBITION/PERMISSION)
  ├─► [Statistical ML]   Supervised Clause Classification (Word+Char TF-IDF + LogisticRegression, 5-fold CV)
  ├─► [Classic NLP]      Playbook Cosine Alignment (TF-IDF cosine similarity vs. balanced market clauses)
  ├─► [Deterministic]    Risk & Asymmetry Scoring + TextRank Extractive Summarization (NumPy + TF-IDF graph)
  ├─► [Statistical NLP]  NMF Topic Clustering, Keyphrases, Missing Protections Audit & Document Comparison
  │
  └─► [Bounded GenAI ~10%] Top-K Flagged Clauses ONLY (compact JSON digest, never raw document)
         ├─ auto     ─► uses Groq, Gemini, or OpenAI if API key is set, else offline deterministic synthesizer
         ├─ offline  ─► zero-API, zero-network linguistic realization over NLP triggers
         ├─ groq     ─► Groq Chat Completions (JSON mode, `qwen/qwen3.8-27b`) with safe offline fallback
         ├─ gemini   ─► Gemini REST API (JSON mode) with safe offline fallback
         ├─ openai   ─► OpenAI REST API (JSON mode) with safe offline fallback
         └─ off      ─► 100% pure classic NLP mode
```

## Project Layout

```text
NLP Project/
├── main.py                             # FastAPI backend (Vercel entrypoint + local Uvicorn)
├── public/index.html                   # Interactive web UI served by Vercel CDN & FastAPI
├── streamlit_app.py                    # Optional local Streamlit dashboard
├── vercel.json                         # Vercel Serverless Function configuration
├── pyproject.toml                      # Lean runtime dependencies & package metadata
├── requirements.txt                    # Lean Vercel Python dependencies
├── requirements-streamlit.txt          # Optional UI dependencies (Streamlit, Altair, Pandas, Rich)
├── .env.example                        # Optional API configuration
├── data/samples/
│   ├── saas_vendor_agreement.txt       # High-risk vendor-favorable SaaS MSA
│   ├── privacy_policy_sample.txt       # Consumer app privacy & terms policy
│   └── balanced_mutual_nda.txt         # Low/medium-risk mutual NDA
├── src/clauselens/
│   ├── config.py                       # Zero-dependency .env loader & Settings
│   ├── schemas.py                      # Pydantic output & telemetry schemas
│   ├── pipeline.py                     # Main ClauseLensPipeline orchestrator
│   ├── genai_brief.py                  # Strictly bounded hybrid GenAI module
│   ├── cli.py                          # Rich CLI (`analyze`, `compare`, `samples`)
│   └── nlp/
│       ├── loader.py                   # TXT / MD / DOCX / PDF ingestion
│       ├── segmentation.py             # Structural clause & sentence splitter
│       ├── ner_patterns.py             # spaCy NER, dependency modality & readability
│       ├── training_data.py            # 240 labeled clauses across 10 categories + playbook
│       ├── classifier.py               # Word+Char TF-IDF + LogisticRegression + explainability
│       ├── risk_scorer.py              # Risk rules, asymmetry inference & TextRank summary
│       └── corpus_analytics.py         # NMF topics, keyphrases, missing protections, doc diff
└── tests/
    └── test_clauselens.py              # Comprehensive unit, API & integration tests
```

## Quickstart

### 1. Run the Web UI + FastAPI Locally (Vercel-compatible)

```bash
uvicorn main:app --reload
# Open http://127.0.0.1:8000
```

### 2. Run the CLI (Works 100% Offline Out-of-the-Box)

```bash
# List built-in sample contracts
PYTHONPATH=src python3 -m clauselens.cli samples

# Analyze the SaaS vendor agreement (auto -> offline deterministic if no API key set)
PYTHONPATH=src python3 -m clauselens.cli analyze saas_vendor_agreement.txt --verbose

# Pure 100% NLP mode (disable even the tiny GenAI step)
PYTHONPATH=src python3 -m clauselens.cli analyze privacy_policy_sample.txt --genai-mode off

# Compare a vendor-heavy SaaS MSA against a balanced Mutual NDA
PYTHONPATH=src python3 -m clauselens.cli compare saas_vendor_agreement.txt balanced_mutual_nda.txt
```

### 3. Optional Local Streamlit Dashboard

```bash
pip install -r requirements-streamlit.txt
python3 -m streamlit run streamlit_app.py
```

### 4. Optional Cloud GenAI Upgrade (`.env`)

Copy `.env.example` to `.env` and add `GROQ_API_KEY`, `GEMINI_API_KEY`, or `OPENAI_API_KEY`:

```bash
cp .env.example .env
```

Even with an API key set, ClauseLens sends **only pre-distilled JSON summaries for at most 3 flagged clauses** by default (never the full contract text) and reports the exact NLP vs. GenAI workload ratio.

### 4. Run Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
