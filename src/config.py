"""
Configuration settings for the Financial Report Analyzer.
"""
import os
from pathlib import Path

# Load .env file from project root
from dotenv import load_dotenv

# Find the project root (where .env should be)
PROJECT_ROOT = Path(__file__).parent.parent
env_path = PROJECT_ROOT / ".env"
load_dotenv(env_path)

# LLM Provider: 'turboquant' (local Apple Silicon MLX) or 'gemini' (API)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "turboquant")

# TurboQuant Settings (local Apple Silicon MLX)
TURBOQUANT_MODEL = os.getenv("TURBOQUANT_MODEL", "mlx-community/Qwen3.5-9B-OptiQ-4bit")
TURBOQUANT_BITS = int(os.getenv("TURBOQUANT_BITS", "4"))
TURBOQUANT_GROUP_SIZE = int(os.getenv("TURBOQUANT_GROUP_SIZE", "64"))
TURBOQUANT_VARIANT = os.getenv("TURBOQUANT_VARIANT", "v2_rotated")
TURBOQUANT_MAX_TOKENS = int(os.getenv("TURBOQUANT_MAX_TOKENS", "768"))

# Google Gemini Settings (API - has rate limits on free tier)
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")

# Embedding Settings
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "huggingface")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-0.6B")

# Vector Store Settings
CHROMA_PERSIST_DIR = "./chroma_db"
COLLECTION_NAME = "financial_reports"

# Document Filtering Keywords
FINANCIAL_KEYWORDS = [
    # English
    "financial position",
    "comprehensive income", 
    "management discussion",
    "statement of financial position",
    "profit and loss",
    "balance sheet",
    "income statement",
    "cash flow",
    "revenue",
    "net profit",
    "total assets",
    "total liabilities",
    "shareholders' equity",
    "debt to equity",
    "risk factors",
    "outlook",
    "business overview",
    # Thai (transliterated)
    "งบการเงิน",
    "งบแสดงฐานะการเงิน",
    "งบกำไรขาดทุน",
    "รายได้",
    "กำไรสุทธิ",
    "สินทรัพย์รวม",
    "หนี้สินรวม",
]

# Sentiment Analysis Keywords
POSITIVE_KEYWORDS = [
    "growth", "expansion", "record-breaking", "increase", "improvement",
    "strong performance", "exceeded expectations", "milestone", "success",
    "opportunity", "optimistic", "confident", "robust", "accelerate"
]

NEGATIVE_KEYWORDS = [
    "challenges", "headwinds", "decline", "decrease", "risk", "uncertainty",
    "difficult", "pressure", "concern", "slowdown", "volatile", "caution",
    "adverse", "loss", "impairment", "restructuring"
]

# Chunk Settings
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 200
