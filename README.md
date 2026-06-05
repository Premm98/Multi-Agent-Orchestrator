# Velocity — Multi-Domain AI Orchestrator

Multi-agent system with a Supervisor that routes questions about **Health, Finance, Sports, and Video Games** to specialized domain agents using RAG + NL-to-SQL.

## Quick Start

```bash
# 1. Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate      # Mac/Linux
# .venv\Scripts\activate       # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set up API key
cp .env.example .env
# Edit .env and add your ANTHROPIC_API_KEY

# 4. Build RAG knowledge indices (first run only)
python -c "from rag.indexer import build_all_indices; build_all_indices()"

# 5. Launch
streamlit run app.py
```

## Architecture

```
Layer 1:  Supervisor Agent (LangGraph)   — intent, context gathering, planning
Layer 2:  Domain Agents × 4             — health, finance, sports, videogames
Layer 3:  Tools                          — NL-to-SQL, RAG retriever, constraints checker
Layer 4:  RAG (FAISS)                    — domain knowledge + business constraints
```

## Test Queries

| Query | Domain |
|-------|--------|
| What is the average BMI of diabetic patients? | Health |
| Show spending by category for account ACC-101 | Finance |
| Who are the top scorers in basketball this season? | Sports |
| Recommend RPG games on PS5 | Video Games |
| What are the health risks of long gaming sessions? | Health + Games |

## Project Structure

```
velocity/
├── app.py                  # Streamlit UI
├── config.py               # Central config
├── supervisor/             # LangGraph orchestrator
├── agents/                 # 4 domain agents
├── tools/                  # NL-to-SQL, RAG, Constraints
├── rag/                    # FAISS indexing + retrieval
├── data/                   # 8 CSV dummy data files
├── knowledge/              # 4 domain knowledge + constraints txt files
└── logs/                   # velocity.log + llm_calls.log
```
