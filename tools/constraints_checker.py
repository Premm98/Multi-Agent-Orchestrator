import re
from pathlib import Path
from langchain_core.tools import BaseTool
from pydantic import Field, PrivateAttr
from config import DOMAIN_KNOWLEDGE
from logging_config.setup import get_logger

logger = get_logger("tools.constraints_checker")

CONSTRAINTS_HEADER_RE = re.compile(
    r"SECTION 2:.*?CONSTRAINTS.*?(?=SECTION 3:|$)", re.DOTALL | re.IGNORECASE
)


def _extract_constraints_section(text: str) -> str:
    match = CONSTRAINTS_HEADER_RE.search(text)
    if match:
        return match.group(0).strip()
    return text


def _find_relevant_paragraphs(constraints_text: str, query: str, max_paragraphs: int = 5) -> list:
    query_words = set(query.lower().split())
    query_words -= {"the", "a", "an", "is", "are", "was", "were", "what", "how", "for", "of", "in", "to"}

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", constraints_text) if p.strip()]
    scored = []
    for para in paragraphs:
        para_lower = para.lower()
        score = sum(1 for word in query_words if word in para_lower)
        if score > 0:
            scored.append((score, para))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [para for _, para in scored[:max_paragraphs]]


class ConstraintsCheckerTool(BaseTool):
    name: str = "constraints_checker"
    description: str = (
        "Check for relevant business constraints, rules, disclaimers, and limitations "
        "before making recommendations or answering questions. "
        "Input: a description of the action or topic you want to check constraints for. "
        "Returns: relevant constraint rules and disclaimers."
    )
    domain: str = Field(default="")

    _constraints_text: str = PrivateAttr(default="")

    def model_post_init(self, __context) -> None:
        self.name = f"constraints_checker_{self.domain}"
        self.description = (
            f"Check {self.domain} domain business rules, disclaimers, and operational constraints. "
            "Always call this before making recommendations. "
            "Input: topic or action to check. Returns: relevant rules and warnings."
        )
        knowledge_file = DOMAIN_KNOWLEDGE.get(self.domain, "")
        if knowledge_file and Path(knowledge_file).exists():
            full_text = Path(knowledge_file).read_text(encoding="utf-8")
            self._constraints_text = _extract_constraints_section(full_text)
            logger.info(f"ConstraintsCheckerTool loaded for domain: {self.domain}")
        else:
            logger.warning(f"Knowledge file not found for domain: {self.domain}")

    def _run(self, query: str) -> str:
        logger.info(f"Constraints check [{self.domain}]: {query[:100]}")
        if not self._constraints_text:
            return "No constraints information available for this domain."

        relevant = _find_relevant_paragraphs(self._constraints_text, query)

        if not relevant:
            header_lines = self._constraints_text.split("\n")[:10]
            general = "\n".join(l for l in header_lines if l.strip())
            return f"No specific constraints matched. General reminder:\n{general}"

        output = f"APPLICABLE CONSTRAINTS FOR '{query}':\n\n" + "\n\n".join(relevant)
        logger.debug(f"Constraints checker returned {len(relevant)} paragraphs for [{self.domain}]")
        return output

    async def _arun(self, query: str) -> str:
        return self._run(query)
