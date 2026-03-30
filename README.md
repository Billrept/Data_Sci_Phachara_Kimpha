# 66011143 Phachara Kimpha

A **Dual-Agent AI System** for analyzing Thai SET financial reports (56-1 One Report). This system uses specialized AI agents to extract financial metrics, analyze management sentiment, and provide investment signals.

> Project context: this repository was developed for the Data Science course at King Mongkut's Institute of Technology Ladkrabang (KMITL) under Mr. Sushish Baral.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    56-1 One Report PDF                       │
└─────────────────────────────┬───────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                   PDF Ingestion Module                       │
│  • Smart page filtering (financial keywords)                 │
│  • Table extraction with structure preservation              │
│  • Document categorization (financial vs narrative)          │
└─────────────────────────────┬───────────────────────────────┘
                              │
              ┌───────────────┴───────────────┐
              ▼                               ▼
┌─────────────────────────┐     ┌─────────────────────────┐
│   ChromaDB (Financial)   │     │   ChromaDB (Narrative)   │
│   • Revenue tables       │     │   • CEO message          │
│   • Balance sheets       │     │   • Risk factors         │
│   • P&L statements       │     │   • Business outlook     │
└────────────┬────────────┘     └────────────┬────────────┘
             │                               │
             ▼                               ▼
┌─────────────────────────┐     ┌─────────────────────────┐
│    🔢 QUANT AGENT       │     │    📝 QUAL AGENT        │
│    (The Accountant)      │     │   (Cynical Analyst)      │
│                          │     │                          │
│  Extracts:               │     │  Chain-of-Thought:       │
│  • Revenue YoY           │     │  • Detects corporate     │
│  • Net Profit YoY        │     │    speak & hidden negs   │
│  • Debt-to-Equity        │     │  • CEO claims vs reality │
│                          │     │  • Risk severity         │
│  Output: JSON metrics    │     │  Output: Pydantic JSON   │
└────────────┬────────────┘     └────────────┬────────────┘
             │                               │
             └───────────────┬───────────────┘
                             ▼
┌─────────────────────────────────────────────────────────────┐
│                    ⚖️ JUDGE AGENT                            │
│                    (The Manager)                             │
│                                                              │
│  • Consistency check (numbers vs narrative alignment)        │
│  • Decision matrix application                               │
│  • Final investment signal generation                        │
│                                                              │
│  Output: 🟢 POSITIVE | 🔴 NEGATIVE | 🟡 MIXED                │
└─────────────────────────────────────────────────────────────┘
```

## Decision Matrix

| Quant (Numbers) | Qual (Text) | Final Verdict | Explanation |
|-----------------|-------------|---------------|-------------|
| + Growth | + Optimistic | 🟢 **POSITIVE** | Financials back up the CEO's vision |
| - Decline | - Pessimistic | 🔴 **NEGATIVE** | Company is shrinking and admits it |
| - Decline | + Optimistic | 🟡 **MIXED** | CEO is hopeful, but numbers are weak |
| + Growth | - Pessimistic | 🟡 **MIXED** | Good numbers but management sees headwinds |

## Tech Stack

- **Framework**: LangGraph (Stateful agent orchestration)
- **LLM**: Using **New** **TurboQuant** on MLX with `mlx-community/Qwen3.5-9B-OptiQ-4bit`
- **Fallback LLM**: Google Gemini API
- **RAG Engine**: ChromaDB + local Hugging Face embeddings (`Qwen/Qwen3-Embedding-0.6B`) + BM25 hybrid retrieval
- **PDF Processing**: pdfplumber + pypdf
- **Interface**: Streamlit

## Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd RAG

# Create virtual environment
python -m venv virt
source virt/bin/activate

# Install dependencies
pip install -r requirements.txt

# Edit .env
# GOOGLE_API_KEY is only required when using Gemini as the LLM provider
```

If this project directory was moved after creating `virt`, rebuild the venv paths:

```bash
python -m venv --upgrade virt
```

TurboQuant requires Apple Silicon (`Darwin arm64`) and the MLX packages from `requirements.txt`.
If you are not on Apple Silicon, switch `LLM_PROVIDER=gemini` in `.env`.

The embedding migration is index-breaking. If you previously indexed documents with any older embedding model, clear `chroma_db` in the app or delete it before re-ingesting.

`Qwen/Qwen3-Embedding-0.6B` downloads from Hugging Face on first load and then runs locally from cache.
If you set `HF_TOKEN`, the first download is faster and avoids unauthenticated Hub warnings.

## Usage

### Web Interface (Recommended)

```bash
source virt/bin/activate
streamlit run app.py
```

This repo ships with `.streamlit/config.toml` setting `server.fileWatcherType = "none"` to avoid noisy `transformers` watcher warnings.
Stop Streamlit with a single `Ctrl+C`.

Then open http://localhost:8501 in your browser.

### Runtime Notes

- Embedding model files should download only on first use per environment; later runs should show `Reusing embeddings: ...` in logs.
- If you change `EMBEDDING_PROVIDER` or `EMBEDDING_MODEL`, clear `chroma_db` and re-index your PDF.
- If analysis output shows `Parse failed`, update to the latest code and re-run analysis; Quant/Qual/Judge now auto-repair non-JSON model output.

### Command Line

```bash
source virt/bin/activate

# Analyze a report
python main.py analyze path/to/report.pdf

# Output as JSON
python main.py analyze report.pdf --json

# Save results to file
python main.py analyze report.pdf -o results.json

# Just ingest without analysis
python main.py ingest report.pdf

# Run demo with mock data
python main.py demo
```

## Project Structure

```
.
├── app.py                      # Streamlit web interface
├── main.py                     # CLI entry point
├── requirements.txt            # Python dependencies
├── .env.example               # Environment template
│
├── src/
│   ├── config.py              # Configuration settings
│   │
│   ├── ingestion/
│   │   ├── pdf_loader.py      # Smart PDF loading with filtering
│   │   └── vector_store.py    # ChromaDB dual-collection store
│   │
│   ├── agents/
│   │   ├── quant_agent.py     # Financial metrics extraction
│   │   ├── qual_agent.py      # Sentiment/tone analysis
│   │   ├── judge_agent.py     # Final verdict synthesis
│   │   └── workflow.py        # LangGraph orchestration
│   │
│   └── tools/
│       └── retrieval_tools.py # RAG search tools
│
└── data/
    └── reports/               # Place PDF reports here
```

## Key Features

### 1. Smart PDF Filtering
Instead of processing all 300+ pages, the system filters pages containing:
- "Financial Position"
- "Comprehensive Income"
- "Management Discussion"
- Revenue/Profit keywords

### 2. Dual-Collection RAG
Separate vector stores for:
- **Financial data**: Tables, numbers, balance sheets
- **Narrative data**: CEO messages, risk factors, outlook

### 3. Cynical Analyst (Corporate Speak Detection)
The Qual Agent uses Chain-of-Thought reasoning to:
- **See through corporate speak**: "Despite challenges..." = Things went badly
- **Detect hidden negatives**: Bad news buried in positive sentences
- **Compare claims vs reality**: What CEO SAYS vs what NUMBERS show
- **Flag disconnects**: Optimistic language but declining profits = Red flag

Corporate speak patterns detected:
- "We remain committed to..." = We failed but won't admit it
- "Headwinds" / "Macroeconomic factors" = Excuses for poor performance
- "Restructuring" / "Right-sizing" = Layoffs and problems
- "One-time charges" = Recurring problems they want to hide

### 4. Consistency Checking
The Judge Agent detects when:
- CEO sounds optimistic but profits are declining (🚩 Red flag)
- Numbers are strong but management warns of challenges

### 5. Hallucination Prevention
- Quant Agent retrieves raw numbers before analysis
- Keyword-based validation cross-checks LLM sentiment analysis
- Pydantic structured output prevents freeform hallucination

## Sample Output

```
============================================================
  🟢 FINAL VERDICT: POSITIVE
  Confidence: HIGH
============================================================

Strong revenue growth (+15.4%) with improving debt metrics. 
Management tone aligns with financial performance.

✅ POSITIVES:
   • Revenue growth exceeds industry average
   • Debt-to-equity improving YoY
   • Management confident in expansion plans

⚠️ NEGATIVES:
   • Currency fluctuation exposure

👁️ WATCH ITEMS:
   • Competition in new markets
   • Regulatory changes pending

🔍 CONSISTENCY CHECK: ✓ Aligned
   Numbers and narrative tell the same story.

📋 RECOMMENDATION:
   Financials and management narrative are aligned positively. 
   The company shows strong fundamentals with improving leverage. 
   Consider as investment opportunity with standard due diligence.
```


## Configuration

Edit `.env` or `src/config.py` to customize:

```python
# Runtime
LLM_PROVIDER = "turboquant"  # or "gemini"
TURBOQUANT_MODEL = "mlx-community/Qwen3.5-9B-OptiQ-4bit"
TURBOQUANT_MAX_TOKENS = 768
EMBEDDING_PROVIDER = "huggingface"
EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"

# Keywords for page filtering
FINANCIAL_KEYWORDS = [
    "financial position",
    "comprehensive income",
    # Add more...
]

# Sentiment detection keywords
POSITIVE_KEYWORDS = ["growth", "expansion", "record-breaking", ...]
NEGATIVE_KEYWORDS = ["challenges", "headwinds", "decline", ...]

# Chunk settings for RAG
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 200
```

TurboQuant/Qwen requests are sent with `/no_think` and direct-answer instructions by default.
If responses are still slower than expected, lower `TURBOQUANT_MAX_TOKENS` further (for example, `512`).


