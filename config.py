import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent

# LLM — OpenRouter
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
MODEL_NAME = "anthropic/claude-sonnet-4-6"
TEMPERATURE = 0.0
MAX_TOKENS = 4096

# Embeddings
EMBED_MODEL = "all-MiniLM-L6-v2"
EMBED_DIM = 384

# Data paths
DATA_DIR = BASE_DIR / "data"
KNOWLEDGE_DIR = BASE_DIR / "knowledge"

# RAG
RAG_INDICES_DIR = BASE_DIR / "rag" / "indices"
RAG_CHUNK_SIZE = 300
RAG_CHUNK_OVERLAP = 50
RAG_TOP_K = 4

# Logs
LOGS_DIR = BASE_DIR / "logs"
LOGS_DIR.mkdir(exist_ok=True)
APP_LOG_FILE = str(LOGS_DIR / "velocity.log")
LLM_LOG_FILE = str(LOGS_DIR / "llm_calls.log")
APP_LOG_MAX_BYTES = 5_000_000
LLM_LOG_MAX_BYTES = 10_000_000
LOG_BACKUP_COUNT = 3

# Agent
MAX_AGENT_ITERATIONS = 6

# NL-to-SQL
NL_TO_SQL_TIMEOUT = 5
NL_TO_SQL_MAX_ROWS = 20

# LangGraph
RECURSION_LIMIT = 25

# Domain CSV files
DOMAIN_CSVS = {
    "health": [
        str(DATA_DIR / "health_patients.csv"),
        str(DATA_DIR / "health_conditions.csv"),
    ],
    "finance": [
        str(DATA_DIR / "finance_transactions.csv"),
        str(DATA_DIR / "finance_portfolios.csv"),
    ],
    "sports": [
        str(DATA_DIR / "sports_athletes.csv"),
        str(DATA_DIR / "sports_events.csv"),
    ],
    "videogames": [
        str(DATA_DIR / "videogames_titles.csv"),
        str(DATA_DIR / "videogames_sessions.csv"),
    ],
}

# Domain knowledge files
DOMAIN_KNOWLEDGE = {
    "health": str(KNOWLEDGE_DIR / "health_knowledge.txt"),
    "finance": str(KNOWLEDGE_DIR / "finance_knowledge.txt"),
    "sports": str(KNOWLEDGE_DIR / "sports_knowledge.txt"),
    "videogames": str(KNOWLEDGE_DIR / "videogames_knowledge.txt"),
}

VALID_DOMAINS = list(DOMAIN_CSVS.keys())
