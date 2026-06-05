from langchain_core.tools import BaseTool
from pydantic import Field
from config import RAG_TOP_K
from rag.loader import search, load_index
from logging_config.setup import get_logger

logger = get_logger("tools.rag_retriever")


class RAGRetrieverTool(BaseTool):
    name: str = "rag_retriever"
    description: str = (
        "Retrieve relevant factual knowledge and context from the domain knowledge base. "
        "Use this to get background information, definitions, guidelines, or domain facts. "
        "Input: a question or topic to search for. Returns: relevant knowledge chunks."
    )
    domain: str = Field(default="")

    def model_post_init(self, __context) -> None:
        self.name = f"rag_retriever_{self.domain}"
        self.description = (
            f"Retrieve relevant {self.domain} domain knowledge, facts, guidelines, and context. "
            "Input: a question or topic. Returns: relevant text chunks from the knowledge base."
        )
        load_index(self.domain)
        logger.info(f"RAGRetrieverTool initialized for domain: {self.domain}")

    def _run(self, query: str) -> str:
        logger.info(f"RAG retrieval [{self.domain}]: {query[:100]}")
        results = search(self.domain, query, k=RAG_TOP_K)

        if not results:
            return "No relevant knowledge found for this query."

        formatted = []
        for i, r in enumerate(results, 1):
            formatted.append(f"[Knowledge Chunk {i}]\n{r['chunk']}")

        output = "\n\n".join(formatted)
        logger.debug(f"RAG retrieved {len(results)} chunks for [{self.domain}]")
        return output

    async def _arun(self, query: str) -> str:
        return self._run(query)
