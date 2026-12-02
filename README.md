# ClauseLens — NLP-First Contract & Policy Clause Analyzer

**ClauseLens** is an explainable **Contract & Privacy Policy Analyzer** built around an **NLP-first** architecture: roughly **~90% of the intelligence runs via classic and statistical NLP** (`spaCy`, `scikit-learn`, `NumPy`, TextRank, NMF), while **~10% uses a strictly bounded GenAI step** solely to translate pre-extracted structured risk digests for the highest-risk clauses into plain-English takeaways.

- **Live Web App (Vercel):** https://clauselens-pi.vercel.app
- **Source Repository:** https://github.com/shlndra/clauselens

---

## Table of Contents

1. [Why NLP-First with Minimal GenAI?](#why-nlp-first-with-minimal-genai)
2. [System Architecture](#system-architecture)
3. [Classic & Statistical NLP Pipeline](#classic--statistical-nlp-pipeline)
4. [Strictly Bounded GenAI Layer](#strictly-bounded-genai-layer)
5. [Project Structure](#project-structure)
6. [Quickstart](#quickstart)
7. [FastAPI REST API Reference](#fastapi-rest-api-reference)
8. [Configuration & Environment Variables](#configuration--environment-variables)
9. [Deploying to Vercel](#deploying-to-vercel)
10. [Sample Corpus & Testing](#sample-corpus--testing)

---

## Why NLP-First with Minimal GenAI?

Sending an entire 20-page contract to an LLM for every task is slow, opaque, expensive, and non-deterministic. ClauseLens flips that model:

| Responsibility | Engine Used | Deterministic / Auditable? |
| :--- | :--- | :--- |
| Document parsing & clause segmentation | Regex hierarchy parser + `spaCy` sentencizer | Yes |
| Named entities, deadlines, monetary caps | `spaCy` NER + legal pattern matchers | Yes |
| Obligation / prohibition / permission detection | `spaCy` dependency tree + syntactic negation | Yes |
| Clause category classification (10 classes) | Word+Char TF-IDF + `LogisticRegression` | Yes |
| Market playbook alignment | TF-IDF cosine similarity vs. balanced templates | Yes |
| Clause risk & party asymmetry scoring | 15 weighted risk rules + 6 balance mitigators | Yes |
| Extractive key-sentence selection | TF-IDF graph **TextRank** + trigger density boost | Yes |
| Topic discovery, keyphrases & contract diff | NMF topic modeling + TF-IDF cosine alignment | Yes |
| **2-sentence plain-English risk brief** | **Bounded GenAI** (or offline template synthesizer) | **Only runs on top-K flagged digests** |

Every analysis report records `nlp_workload_pct` vs. `genai_workload_pct` alongside `clauses_sent_to_genai / total_clauses` and `genai_input_words / doc_word_count`, making the division of work fully transparent.

---

## System Architecture

```text
Document (.txt / .md / .docx / .pdf)
  │
  ├─► [1. Loader & Segmenter]    loader.py + segmentation.py
  │                              Parses headings/numbered clauses & splits sentences via spaCy
  │
  ├─► [2. NER & Modality]        ner_patterns.py
  │                              Extracts ORG/DATE/MONEY/LAW, deadlines, caps, defined terms,
  │                              passive voice ratio, readability grade & deontic modality
  │
  ├─► [3. ML Classifier]         classifier.py + training_data.py
  │                              Word (1,2) + CharWB (4,5) TF-IDF + LogisticRegression
  │                              (240 labeled clauses, 10 classes, 84.6% 5-fold CV accuracy)
  │                              + discriminative n-grams + Playbook cosine similarity
  │
  ├─► [4. Risk & TextRank]       risk_scorer.py
  │                              0–100 risk score, asymmetry direction, exact matched phrases,
  │                              and TextRank extractive sentence per clause
  │
  ├─► [5. Corpus Analytics]      corpus_analytics.py
  │                              NMF topic clusters, TF-IDF keyphrases, missing protection audit,
  │                              and clause-by-clause document comparison
  │
  └─► [6. Bounded GenAI Brief]   genai_brief.py  (GATED: risk >= 45, max_genai_clauses = 3)
         │                       Receives ONLY a compact JSON digest (~20-40 words/clause)
         ├─ auto     ─► Groq / Gemini / OpenAI if configured, else offline synthesizer
         ├─ offline  ─► 100% local deterministic linguistic realization (zero API calls)
         ├─ groq     ─► Groq Chat Completions (qwen/qwen3.8-27b, JSON mode) + fallback
         ├─ gemini   ─► Google Gemini REST API (gemini-2.5-flash, JSON mode) + fallback
         ├─ openai   ─► OpenAI REST API (gpt-4o-mini, JSON mode) + fallback
         └─ off      ─► Disables GenAI completely (100.0% classic NLP mode)
```

---

## Classic & Statistical NLP Pipeline

### 1. Document Loading & Structural Segmentation
- **Files:** [`src/clauselens/nlp/loader.py`](src/clauselens/nlp/loader.py), [`src/clauselens/nlp/segmentation.py`](src/clauselens/nlp/segmentation.py)
- Supports `.txt`, `.md`, `.docx` (via `python-docx`), and optional `.pdf` (via `pypdf`).
- Recognizes numbered clauses (`1.`, `1.1`, `2.3.4`), titled sections (`SECTION`, `ARTICLE`, `CLAUSE`), Markdown headers, and ALL-CAPS headings. Automatically attaches top-level banners cleanly without swallowing section titles, splits monolithic blocks (>280 words) along sentence boundaries, and segments sentences via `spaCy` (`en_core_web_sm`).

### 2. Named Entity Recognition, Legal Patterns & Dependency Modality
- **File:** [`src/clauselens/nlp/ner_patterns.py`](src/clauselens/nlp/ner_patterns.py)
- **NER:** Extracts `ORG`, `PERSON`, `DATE`, `MONEY`, `PERCENT`, `LAW`, `GPE`, and `TIME` via `spaCy`.
- **Legal Pattern Extractors:**
  - `DEADLINE_RE`: Extracts notice windows and cure periods (e.g., `at least 90 days`, `within 30 days`).
  - `MONEY_CAP_RE`: Extracts monetary figures and fee-based liability caps (e.g., `$100`, `12 months of fees`).
  - `DEFINED_TERM_RE`: Captures quoted defined terms (e.g., `"Confidential Information"`, `"Customer Data"`).
- **Dependency-Based Deontic Modality:** Walks each sentence's dependency tree (`nsubj`, `nsubjpass`, `aux`, `auxpass`, `neg`) to identify who holds an obligation or restriction (`OBLIGATION`, `PROHIBITION`, `PERMISSION`, `CONDITION`, `DECLARATION`) and whether syntactic negation (`shall not`, `may not`, `neither party`, `under no circumstances`) flips a modal verb into a prohibition.
- **Complexity & Readability:** Computes Flesch-Kincaid grade level, passive-voice sentence ratio (`nsubjpass`/`auxpass`), average sentence length, and legalese token density.

### 3. Supervised Clause Classifier & Playbook Benchmarking
- **Files:** [`src/clauselens/nlp/classifier.py`](src/clauselens/nlp/classifier.py), [`src/clauselens/nlp/training_data.py`](src/clauselens/nlp/training_data.py)
- Trained on **240 curated clauses (24 per class)** across **10 categories**:
  - `Confidentiality`, `Termination & Renewal`, `Indemnification`, `Limitation of Liability`, `Data Privacy & Security`, `Intellectual Property`, `Payment & Fees`, `Governing Law & Dispute`, `Warranties & Disclaimers`, `General & Force Majeure`.
- **Feature Union:** Weighted combination of word `(1, 2)` TF-IDF (`weight=1.45`) and character-boundary `(4, 5)` `char_wb` TF-IDF (`weight=0.55`) fed into class-balanced `LogisticRegression(C=3.0)`.
- **Verified 5-Fold Stratified CV:** **84.6% Accuracy** / **84.9% Macro-F1**.
- **Explainability:** Multiplies each clause's word TF-IDF vector against the predicted class coefficients to surface the top 5 discriminative n-grams, and calculates cosine similarity against 10 balanced market-standard `PLAYBOOK_CLAUSES`.

### 4. Deterministic Risk Scoring, Asymmetry & TextRank
- **File:** [`src/clauselens/nlp/risk_scorer.py`](src/clauselens/nlp/risk_scorer.py)
- Evaluates **15 explicit risk rules** (`UNILATERAL_CHANGE`, `IMPLIED_ACCEPTANCE`, `PERPETUAL_IRREVOCABLE_LICENSE`, `AUTO_RENEWAL_LOCKIN`, `LONG_NOTICE_WINDOW`, `UNCAPPED_INDEMNITY`, `ALL_CLAIMS_NO_CAP`, `SOLE_DISCRETION`, `TERMINATE_WITHOUT_CAUSE`, `CLASS_ACTION_ARBITRATION`, `BROAD_DATA_SHARING`, `INDEFINITE_RETENTION`, `NON_REFUNDABLE`, `AS_IS_DISCLAIMER`, `VENDOR_CAP_EXCLUSION`) and **6 mitigating reciprocity/safeguard patterns** (`either party`, `prior written consent`, `pro-rata refund`, `30 days cure`, `opt-in consent`, `encryption/deletion`).
- Maps numeric scores `0–100` to `LOW` (`<28`), `MEDIUM` (`28–51`), `HIGH` (`52–74`), or `CRITICAL` (`>=75`), and infers party balance (`Vendor-Favorable`, `Customer-Favorable`, `Mutual / Balanced`, `Neutral`).
- **TextRank Extractive Summarizer:** Runs 25 power iterations (`damping=0.85`) over the sentence TF-IDF cosine similarity matrix boosted by matched trigger density to select the single most informative verbatim sentence per clause.

### 5. Corpus Analytics & Document Diff
- **File:** [`src/clauselens/nlp/corpus_analytics.py`](src/clauselens/nlp/corpus_analytics.py)
- **NMF Topic Modeling:** Clusters clauses into latent thematic groups with top terms (`TfidfVectorizer` + `NMF`).
- **Missing Baseline Protections Audit:** Checks for core safeguards (`Confidentiality`, `Limitation of Liability`, `Termination & Renewal`, `Data Privacy & Security`, `Governing Law & Dispute`).
- **Clause-by-Clause Comparison (`compare_document_reports`):** Aligns clauses across two documents using TF-IDF cosine similarity, tagging pairs as `MATCHED`, `DIVERGENT`, `ONLY_IN_A`, or `ONLY_IN_B` with exact risk deltas.

---

## Strictly Bounded GenAI Layer

**File:** [`src/clauselens/genai_brief.py`](src/clauselens/genai_brief.py)

1. **Risk Gating:** Only clauses with `risk.score >= 45` are eligible, capped at `max_genai_clauses` (default `3`). If a balanced document has no clauses scoring `>= 45` (such as `balanced_mutual_nda.txt`), **0 GenAI calls are made (`100.0% NLP / 0.0% GenAI`)**.
2. **Digest-Only Input:** GenAI never receives the full contract text. It receives a compact JSON object per flagged clause containing only `id`, `cat`, `risk`, `asymmetry`, `triggers`, `deadlines`/`caps`, and a `<=130`-character `excerpt`.
3. **Zero-SDK REST Backends + Automatic Fallback:** Cloud backends (`groq`, `gemini`, `openai`) use Python's standard library `urllib.request` with strict timeouts (`18s`) and JSON response parsing (`_parse_json_object`). Any API error, missing key, or network issue falls back transparently to `offline-deterministic` linguistic realization and records `fallback_reason`.

---

## Project Structure

```text
NLP Project/
├── main.py                             # FastAPI entrypoint (Vercel Serverless + local Uvicorn)
├── public/index.html                   # Interactive single-page web UI (served at /)
├── streamlit_app.py                    # Optional local Streamlit dashboard
├── vercel.json                         # Vercel Function timeout & excludeFiles config
├── pyproject.toml                      # Lean runtime dependencies & package metadata
├── requirements.txt                    # Lean Vercel Python dependencies
├── requirements-streamlit.txt          # Optional UI dependencies (Streamlit, Altair, Pandas, Rich)
├── .env.example                        # Environment configuration template
├── data/samples/
│   ├── saas_vendor_agreement.txt       # High-risk vendor-favorable SaaS MSA
│   ├── privacy_policy_sample.txt       # Consumer app privacy & terms policy
│   └── balanced_mutual_nda.txt         # Low-risk balanced mutual NDA
├── src/clauselens/
│   ├── __init__.py
│   ├── config.py                       # Zero-dependency .env parser & Settings
│   ├── schemas.py                      # Pydantic v2 models for reports & metrics
│   ├── pipeline.py                     # Main ClauseLensPipeline orchestrator
│   ├── genai_brief.py                  # Gated hybrid GenAI / offline brief synthesizer
│   ├── cli.py                          # Rich CLI (`analyze`, `compare`, `samples`)
│   └── nlp/
│       ├── __init__.py
│       ├── loader.py                   # TXT / MD / DOCX / PDF text extraction
│       ├── segmentation.py             # Structural clause & sentence segmenter
│       ├── ner_patterns.py             # spaCy NER, deadlines/caps & dependency modality
│       ├── training_data.py            # 240 labeled clauses (10 classes) + 10 playbook items
│       ├── classifier.py               # Word+Char TF-IDF + LogisticRegression classifier
│       ├── risk_scorer.py              # Risk rules, asymmetry inference & TextRank
│       └── corpus_analytics.py         # NMF topics, keyphrases, missing audit & comparison
└── tests/
    └── test_clauselens.py              # Unit, CLI, FastAPI & pipeline tests
```

---

## Quickstart

### 1. Install Dependencies

For the **FastAPI web app & core NLP engine**:

```bash
pip install -r requirements.txt
```

For the **CLI (`rich`) and optional Streamlit UI**:

```bash
pip install -r requirements-streamlit.txt
```

### 2. Run the Web App Locally (FastAPI + Web UI)

```bash
uvicorn main:app --reload
# Open http://127.0.0.1:8000
```

### 3. Run the CLI

```bash
# List built-in sample documents
PYTHONPATH=src python3 -m clauselens.cli samples

# Analyze with auto backend (uses Groq/Gemini/OpenAI if key set, else offline deterministic)
PYTHONPATH=src python3 -m clauselens.cli analyze saas_vendor_agreement.txt --verbose

# Force 100% classic NLP mode (disable GenAI completely)
PYTHONPATH=src python3 -m clauselens.cli analyze privacy_policy_sample.txt --genai-mode off

# Force offline deterministic brief and save JSON report
PYTHONPATH=src python3 -m clauselens.cli analyze saas_vendor_agreement.txt --genai-mode offline --json-out report.json

# Compare two agreements clause-by-clause
PYTHONPATH=src python3 -m clauselens.cli compare saas_vendor_agreement.txt balanced_mutual_nda.txt
```

### 4. Run the Optional Streamlit Dashboard

```bash
python3 -m streamlit run streamlit_app.py
```

### 5. Use as a Python Library

```python
from clauselens import ClauseLensPipeline

pipeline = ClauseLensPipeline.with_mode(genai_mode="auto", max_genai_clauses=3)
report = pipeline.analyze_file("data/samples/saas_vendor_agreement.txt")

print(report.metrics.overall_risk_score, report.metrics.overall_risk_level)
print(report.genai_usage.nlp_workload_pct, report.genai_usage.genai_workload_pct)
```

---

## FastAPI REST API Reference

Interactive OpenAPI docs are available locally at `/docs`.

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the interactive HTML/JS UI (`public/index.html`) |
| `GET` | `/api/health` | Health status, classifier 5-fold CV metrics, and available sample filenames |
| `GET` | `/api/samples` | Returns all built-in sample documents with word counts and text |
| `POST` | `/api/analyze` | Analyzes JSON payload (`document_name`, `text`, `genai_mode`, `max_genai_clauses`, optional session API keys) |
| `POST` | `/api/analyze-file` | Multipart upload for `.txt`, `.md`, `.docx` (max 4 MB) |
| `POST` | `/api/compare` | Clause-by-clause TF-IDF cosine comparison between `doc_a` and `doc_b` |

Example request against the live deployment:

```bash
curl -X POST https://clauselens-pi.vercel.app/api/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "document_name": "vendor_terms.txt",
    "text": "1. Amendments\nProvider may modify these terms at any time without prior notice, and continued use constitutes binding acceptance.",
    "genai_mode": "auto",
    "max_genai_clauses": 2
  }'
```

---

## Configuration & Environment Variables

Copy `.env.example` to `.env` for local configuration (`.env` is gitignored):

```bash
cp .env.example .env
```

| Variable | Default | Description |
| :--- | :--- | :--- |
| `CLAUSELENS_GENAI_MODE` | `auto` | `auto`, `offline`, `groq`, `gemini`, `openai`, or `off` |
| `CLAUSELENS_MAX_GENAI_CLAUSES` | `3` | Hard cap (`0–10`) on flagged clauses sent to GenAI |
| `GROQ_API_KEY` | `""` | Optional Groq API key (`gsk_...`) |
| `GROQ_MODEL` | `qwen/qwen3.8-27b` | Groq chat completions model |
| `GEMINI_API_KEY` | `""` | Optional Google Gemini API key |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model ID |
| `OPENAI_API_KEY` | `""` | Optional OpenAI API key |
| `OPENAI_MODEL` | `gpt-4o-mini` | OpenAI chat model |

In `auto` mode, provider precedence is **Groq → Gemini → OpenAI → Offline Deterministic**.

---

## Deploying to Vercel

ClauseLens is configured for **Vercel FastAPI (Python 3.12)** out of the box:

- **Lean Bundle Sizing:** Vercel Python functions have a 500 MB standard unzipped size limit. Heavy UI packages (`streamlit`, `altair`, `pandas`, `rich`) are isolated in [`requirements-streamlit.txt`](requirements-streamlit.txt), while [`pyproject.toml`](pyproject.toml) / [`requirements.txt`](requirements.txt) ship only the core FastAPI + NLP dependencies (`~422.86 MB` pre-optimization on Vercel).
- **Direct `en_core_web_sm` Wheel:** `pyproject.toml` and `requirements.txt` reference the official `en_core_web_sm-3.8.0` wheel URL directly so `uv`/`pip` installs the spaCy English pipeline during build without requiring runtime downloads.
- **Function Config ([`vercel.json`](vercel.json)):** Sets `maxDuration: 60` on `main.py` and excludes `tests/**`, `streamlit_app.py`, and `requirements-streamlit.txt` from the serverless function bundle.
- **Production Environment Variables:** Add `GROQ_API_KEY`, `GEMINI_API_KEY`, or `OPENAI_API_KEY` as encrypted environment variables in your Vercel project settings (never commit keys to Git).

---

## Sample Corpus & Testing

### Built-in Samples

- **`saas_vendor_agreement.txt`** — Vendor-favorable SaaS MSA (`HIGH` risk `57/100`): flags unilateral amendments, mandatory arbitration & class-action waiver, perpetual/irrevocable license, uncapped customer indemnity, and missing data privacy protections.
- **`privacy_policy_sample.txt`** — App Privacy & Terms (`MEDIUM` risk `41/100`): flags behavioral ad sharing, AI model training, indefinite retention, broad user-content licensing, and binding arbitration.
- **`balanced_mutual_nda.txt`** — Mutual NDA (`LOW` risk `11/100`): demonstrates reciprocal confidentiality, bounded liability, and `0` clauses sent to GenAI (`100.0% Classic NLP`).

### Run the Test Suite

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

The test suite verifies clause segmentation, spaCy NER & syntactic negation modality, 5-fold classifier accuracy/macro-F1 (`>= 80%`), risk separation, bounded GenAI caps, mocked Groq/Gemini success & offline fallback behavior, `.docx` ingestion, document comparison, CLI commands, and all FastAPI endpoints.
