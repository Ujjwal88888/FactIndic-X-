# FactIndic-X: Evidence-Grounded Factuality Evaluation and Hallucination Correction for Multilingual Indic and Code-Mixed Summarization

FactIndic-X is a research-oriented NLP system designed to detect factual hallucinations in generated summaries across **5 major Indian languages + English**, extract individual testable atomic propositions, verify claims against source documents using GPU-accelerated multi-signal hybrid retrieval and cross-lingual neural inference, and rewrite unsupported claims using evidence-grounded corrections.

---

## 1. Supported Languages

| Language | Script | Numeral System | Regional Benchmark Domain |
| :--- | :--- | :--- | :--- |
| **English** | Latin (`a-z`) | Standard (`0-9`) | Space Exploration (ISRO Chandrayaan-3) |
| **Hindi (हिन्दी)** | Devanagari (`\u0900-\u097F`) | Devanagari (`०-९`) | Solar Missions (ISRO Aditya-L1) |
| **Bengali (বাংলা)** | Bengali (`\u0980-\u09FF`) | Bengali (`০-৯`) | Infrastructure (Kolkata Underwater Metro) |
| **Tamil (தமிழ்)** | Tamil (`\u0B80-\u0BFF`) | Tamil / Western (`0-9`) | Aerospace (Kulasekarapattinam Spaceport) |
| **Telugu (తెలుగు)** | Telugu (`\u0C00-\u0C7F`) | Telugu (`౦-౯`) | Irrigation (Polavaram National Project) |
| **Hinglish / Code-Mixed** | Romanized / Mixed | Arabic + Indic scales | Fintech & Payments (UPI Growth & NPCI) |

---

## 2. Research Motivation & Core Architecture

Abstractive summarization models frequently generate fluent text that contains factual hallucinations—especially in Indic languages and code-mixed varieties where token mixing, transliteration variants across scripts (e.g. *ISRO* $\leftrightarrow$ *इसरो* $\leftrightarrow$ *ইসরো* $\leftrightarrow$ *இஸ்ரோ* $\leftrightarrow$ *ఇస్రో*), and non-Western numerical formats lead to severe evaluation failures in off-the-shelf English-only checkers.

FactIndic-X solves this through an evidence-grounded, multi-signal verification and correction architecture:

```
[Source Document (TXT/PDF/DOCX)]
               │
               ▼
1. [Ingestion & Indic Normalization] ─── (Devanagari/Bengali/Telugu NFC, Danda '।', Numeral Normalization)
               │
       ┌───────┴────────────────────────┐
       ▼                                ▼
[Baseline Summarizer]       [Factuality-Aware Summarizer]
(Centrality & Lead-Biased)  (Entity-Anchored & Grounded)
       │                                │
       ▼                                ▼
2. [Atomic Claim Extraction] ─── (Conjunction Resolution & Clause Decomposition across 5 Scripts)
       │
       ▼
3. [Hybrid Evidence Retrieval] ─── (BM25 Lexical + SentenceTransformers Multilingual MiniLM on CUDA)
       │
       ▼
4. [Multi-Signal Verification] ─── (Cross-Lingual NLI + Multi-Script Entity Alignment + Numeral & Date Checker)
       │
       ▼
5. [Hallucination Classification] ─── (Intrinsic Contradiction, Extrinsic Unsupported, Entity/Num Distortion)
       │
       ▼
6. [Evidence-Grounded Correction] ─── (Surgical Entity/Quantity Rewrite & Unverifiable Claim Pruning)
       │
       ▼
7. [Re-Verification & Metrics] ─── (Second-Pass Verification, Factuality Delta & Error Reduction %)
```

---

## 3. Key Features

- **Multilingual Document Ingestion**: Supports `.txt`, `.pdf` (via PyMuPDF and pypdf), and `.docx` (via python-docx) with language detection across English, Hindi, Bengali, Tamil, Telugu, and Hinglish.
- **Dual Summarization**: Conventional centrality-based baseline summarization vs. factuality-aware, entity-anchored summarization.
- **Atomic Claim Extraction**: Decomposes compound clauses into verifiable propositions preserving subject-predicate grounding.
- **Hybrid Evidence Retrieval**: Combines BM25 lexical retrieval and dense cross-lingual representations (`paraphrase-multilingual-MiniLM-L12-v2`) on GPU CUDA with score fusion:
  $$\text{Score}_{\text{hybrid}}(p, c) = \alpha \cdot \text{Dense}(p, c) + (1 - \alpha) \cdot \text{BM25}(p, c)$$
- **Multi-Signal Verification**:
  1. *Cross-Lingual Neural NLI*: Entailment, Neutral, Contradiction inference via dense representations + multi-lingual polarity checking.
  2. *Named Entity Alignment*: Multi-script transliteration synsets across English, Hindi, Bengali, Tamil, and Telugu.
  3. *Numerical & Date Checker*: Normalizes Devanagari (`०-९`), Bengali (`০-৯`), and Telugu (`౦-౯`) numerals to standard digits while checking units (*crore*, *lakh*, *কোটি*, *கோடி*, *కోట్లు*, *%*, *MW*).
- **Evidence-Based Correction**: Rewrites contradicted numerical and entity values from verified evidence and prunes ungrounded assertions.
- **Empirical Evaluation Module**: Real calculated ROUGE-1/2/L, claim-level Precision/Recall/F1, hallucination reduction %, and multi-signal ablation studies.
- **Persistent Storage**: SQLite database (`factindic_x.db`) for experiment history and benchmark metrics.

---

## 4. Directory Structure

```
NLP PROJECT/
├── backend/
│   ├── app/
│   │   ├── config.py              # CUDA/CPU settings and model configurations
│   │   ├── database.py            # SQLite database schema and persistence
│   │   ├── main.py                # FastAPI endpoints and pipeline controller
│   │   ├── models/schemas.py      # Pydantic schemas (supporting 5 languages)
│   │   ├── ingestion/
│   │   │   ├── document_parser.py # TXT, PDF, DOCX parsers
│   │   │   └── text_cleaner.py    # 5-language normalizer, numeral mapper, language detection
│   │   ├── summarization/
│   │   │   ├── baseline_summarizer.py
│   │   │   └── factuality_aware.py
│   │   ├── claim_extraction/
│   │   │   └── extractor.py       # Atomic proposition extractor for 5 languages
│   │   ├── retrieval/
│   │   │   ├── passage_chunker.py
│   │   │   └── hybrid_retriever.py# BM25 + CUDA sentence-transformers MiniLM
│   │   ├── verification/
│   │   │   ├── nli_verifier.py    # Neural cross-lingual NLI
│   │   │   ├── entity_checker.py  # Multi-script named entity consistency
│   │   │   ├── numerical_checker.py # Multi-script numeral & date checks
│   │   │   └── ensemble_verifier.py # Multi-signal calibration
│   │   ├── correction/
│   │   │   ├── evidence_corrector.py # Grounded rewriting and pruning
│   │   │   └── re_verifier.py     # Re-verification delta calculator
│   │   ├── evaluation/
│   │   │   ├── metrics.py         # ROUGE and claim factuality metrics
│   │   │   ├── perturbations.py   # Controlled adversarial injection
│   │   │   └── benchmark_runner.py# Ablation and language benchmark runner
│   │   └── datasets/
│   │       ├── loader.py          # CSV/JSONL dataset parser and exporter
│   │       └── sample_benchmarks.py # Curated benchmarks across all 5 languages
│   └── tests/                     # 20 automated unit tests (100% passing)
├── frontend/                      # Modern React 19 + TypeScript + Tailwind CSS UI
│   ├── src/
│   │   ├── components/            # 6 research workspace views
│   │   ├── services/api.ts        # Backend API service
│   │   └── types/index.ts         # TypeScript interfaces
├── data/
│   └── benchmark_samples.jsonl    # Curated reproducible benchmark articles in 5 languages
├── requirements.txt               # Backend Python dependencies
└── README.md
```

---

## 5. Installation and Setup (Windows / NVIDIA GPU / CPU)

### Prerequisites
- Python 3.10+ (Tested on Python 3.13 with PyTorch 2.6.0+cu124 on CUDA GPU)
- Node.js 18+ and npm

### Step 1: Install Python Dependencies
```powershell
python -m pip install -r requirements.txt
```

### Step 2: Run Unit Tests
To verify all 20 tests across all 5 Indian languages (English, Hindi, Bengali, Tamil, Telugu):
```cmd
python run_tests.py
```
*(Or simply `pytest` / `python -m pytest` from anywhere in the project — all 20 tests pass in ~16s on CUDA)*

### Step 3: Start the Backend Server (Terminal 1)
In your first terminal:
```cmd
python run_backend.py
```
- API URL: `http://127.0.0.1:8000`
- Swagger Interactive Docs: `http://127.0.0.1:8000/docs`

### Step 4: Start the Frontend UI (Terminal 2)
In a second terminal:
```cmd
cd frontend
npm run dev
```
Open `http://localhost:5173` in your browser.

---

## 6. Web Application Pages

1. **Home & Showcase**: Hardware status (NVIDIA GPU / CPU), interactive 7-stage pipeline diagram, and **1-Click 5-Language Demonstration Cards** (English, Hindi, Bengali, Tamil, Telugu, Hinglish).
2. **Summarization Workspace**: Language selector pills, quick sample carousel, document upload (TXT, PDF, DOCX), dual summary generator, side-by-side comparison, and interactive color-coded claim highlighting (🟢 Supported, 🔴 Contradicted, 🟡 Unverifiable).
3. **Claim Verification View**: Individual claim cards with multi-signal breakdown bars (NLI inference, entity consistency, numerical accuracy, dense semantic cosine), retrieved supporting evidence snippets, and human-readable rationales.
4. **Correction Workspace**: Visual diff between original and corrected summaries, evidence cards, copy-to-clipboard, and empirical before/after delta badges.
5. **Evaluation Dashboard**: Benchmark runner across all 5 languages, controlled synthetic perturbation testing (Entity Swap, Number Distortion, Negation), multi-signal ablation table, and CSV/JSON export.
6. **Research Specification**: Mathematical formulations, hallucination taxonomy, cross-lingual challenges, and citation block.
