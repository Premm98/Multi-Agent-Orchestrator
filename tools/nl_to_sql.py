import threading
import re
import pandas as pd
import openai
from pathlib import Path
from typing import Optional
from langchain_core.tools import BaseTool
from pydantic import Field, PrivateAttr
from config import MODEL_NAME, OPENROUTER_API_KEY, OPENROUTER_BASE_URL, NL_TO_SQL_TIMEOUT, NL_TO_SQL_MAX_ROWS
from logging_config.setup import get_logger

logger = get_logger("tools.nl_to_sql")
llm_logger = get_logger("llm")

FORBIDDEN_TOKENS = [
    "__import__", "__builtins__", "__class__", "__subclasses__",
    "open(", "exec(", "eval(", "compile(",
    "os.", "sys.", "subprocess", "socket",
    "importlib", "shutil", "glob",
]

CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL)


class NLToSQLTool(BaseTool):
    name: str = "nl_to_sql"
    description: str = (
        "Use this tool to query structured data. Converts a natural language question "
        "into a pandas operation on the domain's CSV data tables. "
        "Input: a plain English question about the data (e.g., 'What is the average BMI of diabetic patients?'). "
        "Returns: query result as a formatted string."
    )
    domain: str = Field(default="")
    csv_paths: list = Field(default_factory=list)

    # Private attrs for loaded data (not Pydantic fields)
    _dataframes: dict = PrivateAttr(default_factory=dict)
    _schema_summary: str = PrivateAttr(default="")

    def model_post_init(self, __context) -> None:
        self.name = f"nl_to_sql_{self.domain}"
        self.description = (
            f"Query structured {self.domain} data using natural language. "
            "Input: a plain English question about the data. "
            "Returns: a formatted result string from the data tables."
        )
        self._load_data()

    def _load_data(self) -> None:
        schema_parts = []
        for path in self.csv_paths:
            p = Path(path)
            if not p.exists():
                logger.warning(f"CSV file not found: {path}")
                continue
            table_name = p.stem
            df = pd.read_csv(path)
            self._dataframes[table_name] = df
            col_info = ", ".join(f"{col} ({dtype})" for col, dtype in df.dtypes.items())
            sample = df.head(3).to_string(index=False, max_cols=10)
            schema_parts.append(
                f"Table: {table_name}\nColumns: {col_info}\nSample rows:\n{sample}"
            )
            logger.info(f"Loaded table '{table_name}': {len(df)} rows, {len(df.columns)} columns")
        self._schema_summary = "\n\n".join(schema_parts)

    def _generate_code(self, query: str) -> str:
        client = openai.OpenAI(api_key=OPENROUTER_API_KEY, base_url=OPENROUTER_BASE_URL)
        system_prompt = (
            "You are a Python/pandas code generator. Write a single Python code block that answers "
            "a natural language query using pre-loaded pandas DataFrames.\n\n"
            "RULES:\n"
            "- DataFrames are available as variables named exactly as their table names.\n"
            "- Assign the final answer to a variable named `result`.\n"
            "- `result` must be a string, number, or pandas DataFrame/Series.\n"
            "- Do NOT import anything. No open(), exec(), eval(), __import__(), os, sys, subprocess.\n"
            "- Keep code under 20 lines.\n"
            "- If the query cannot be answered with available data, set result = 'DATA_NOT_AVAILABLE'.\n"
            "- Wrap your code in a Python code block (```python ... ```).\n"
            "- Use pd.to_numeric(col, errors='coerce') when numeric conversion may be needed.\n"
        )
        user_prompt = f"AVAILABLE TABLES:\n{self._schema_summary}\n\nQUERY: {query}"

        llm_logger.debug(
            "nl_to_sql_request",
            extra={"extra_data": {"event": "llm_start", "tool": "nl_to_sql", "query": query[:200]}},
        )

        response = client.chat.completions.create(
            model=MODEL_NAME,
            max_tokens=512,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        code_text = response.choices[0].message.content.strip()

        llm_logger.debug(
            "nl_to_sql_response",
            extra={"extra_data": {"event": "llm_end", "tool": "nl_to_sql", "raw_code": code_text[:500]}},
        )

        match = CODE_BLOCK_RE.search(code_text)
        if match:
            return match.group(1).strip()
        return code_text.strip()

    def _check_forbidden(self, code: str) -> Optional[str]:
        for token in FORBIDDEN_TOKENS:
            if token in code:
                return token
        return None

    def _safe_exec(self, code: str) -> str:
        forbidden = self._check_forbidden(code)
        if forbidden:
            logger.warning(f"Blocked forbidden token in generated code: {forbidden}")
            return f"ERROR: Code generation produced unsafe code (blocked token: {forbidden})."

        namespace = {"pd": pd, **self._dataframes}
        result_container: dict = {}

        def run():
            try:
                exec(code, namespace)
                result_container["value"] = namespace.get("result", "No result variable found.")
            except Exception as e:
                result_container["error"] = str(e)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        thread.join(timeout=NL_TO_SQL_TIMEOUT)

        if thread.is_alive():
            logger.error("NL-to-SQL execution timed out.")
            return f"ERROR: Query execution timed out (>{NL_TO_SQL_TIMEOUT}s)."

        if "error" in result_container:
            logger.warning(f"NL-to-SQL execution error: {result_container['error']}")
            return f"ERROR: {result_container['error']}"

        val = result_container.get("value", "No result.")
        if isinstance(val, pd.DataFrame):
            return val.head(NL_TO_SQL_MAX_ROWS).to_string(index=False)
        if isinstance(val, pd.Series):
            return val.head(NL_TO_SQL_MAX_ROWS).to_string()
        return str(val)

    def _run(self, query: str) -> str:
        logger.info(f"NL-to-SQL query: {query[:100]}")
        if not self._dataframes:
            return "No data available. CSV files could not be loaded."
        try:
            code = self._generate_code(query)
            logger.debug(f"Generated pandas code:\n{code}")
            result = self._safe_exec(code)
            logger.info(f"NL-to-SQL result preview: {result[:200]}")
            return result
        except Exception as e:
            logger.error(f"NL-to-SQL failed: {e}", exc_info=True)
            return f"ERROR: Failed to process query. {str(e)}"

    async def _arun(self, query: str) -> str:
        return self._run(query)
