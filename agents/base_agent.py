from typing import Any
from langchain_openai import ChatOpenAI
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.callbacks import BaseCallbackHandler
from config import MODEL_NAME, TEMPERATURE, MAX_AGENT_ITERATIONS, OPENROUTER_API_KEY, OPENROUTER_BASE_URL
from logging_config.setup import get_logger

logger = get_logger("agents.base")
llm_logger = get_logger("llm")


class LoggingCallbackHandler(BaseCallbackHandler):
    def __init__(self, domain: str):
        super().__init__()
        self.domain = domain

    def on_llm_start(self, serialized: dict, prompts: list, **kwargs: Any) -> None:
        llm_logger.debug(
            f"llm_start [{self.domain}]",
            extra={"extra_data": {"event": "llm_start", "domain": self.domain, "prompt_preview": str(prompts)[:300]}},
        )

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        try:
            output = response.generations[0][0].text[:500]
        except Exception:
            output = str(response)[:500]
        llm_logger.debug(
            f"llm_end [{self.domain}]",
            extra={"extra_data": {"event": "llm_end", "domain": self.domain, "output_preview": output}},
        )

    def on_tool_start(self, serialized: dict, input_str: str, **kwargs: Any) -> None:
        tool_name = serialized.get("name", "unknown")
        logger.info(
            f"Tool call [{self.domain}]: {tool_name}",
            extra={"extra_data": {"event": "tool_start", "domain": self.domain, "tool": tool_name, "input": str(input_str)[:200]}},
        )

    def on_tool_end(self, output: str, **kwargs: Any) -> None:
        logger.debug(
            f"Tool result [{self.domain}]",
            extra={"extra_data": {"event": "tool_end", "domain": self.domain, "output_preview": str(output)[:300]}},
        )

    def on_agent_action(self, action: Any, **kwargs: Any) -> None:
        logger.info(
            f"Agent action [{self.domain}]: {action.tool}",
            extra={"extra_data": {"event": "agent_action", "domain": self.domain, "tool": action.tool}},
        )

    def on_agent_finish(self, finish: Any, **kwargs: Any) -> None:
        logger.info(
            f"Agent finished [{self.domain}]",
            extra={"extra_data": {"event": "agent_finish", "domain": self.domain}},
        )

    def on_llm_error(self, error: Exception, **kwargs: Any) -> None:
        llm_logger.error(
            f"LLM error [{self.domain}]: {error}",
            extra={"extra_data": {"event": "llm_error", "domain": self.domain, "error": str(error)}},
        )


class BaseDomainAgent:
    def __init__(self, domain: str, tools: list, system_prompt: str):
        self.domain = domain
        self.tools = tools
        self._executor = self._build_executor(domain, tools, system_prompt)
        logger.info(f"Domain agent ready: {domain}")

    def _build_executor(self, domain: str, tools: list, system_prompt: str) -> AgentExecutor:
        llm = ChatOpenAI(
            model=MODEL_NAME,
            openai_api_key=OPENROUTER_API_KEY,
            openai_api_base=OPENROUTER_BASE_URL,
            temperature=TEMPERATURE,
            max_tokens=2048,
        )
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ])
        agent = create_tool_calling_agent(llm, tools, prompt)
        return AgentExecutor(
            agent=agent,
            tools=tools,
            max_iterations=MAX_AGENT_ITERATIONS,
            verbose=False,
            handle_parsing_errors=True,
            callbacks=[LoggingCallbackHandler(domain)],
        )

    def run(self, query: str, context: dict = None) -> str:
        context_str = ""
        if context:
            context_str = "\n\nContext from supervisor:\n" + "\n".join(
                f"  {k}: {v}" for k, v in context.items() if v
            )
        full_input = query + context_str
        logger.info(f"Running {self.domain} agent: {query[:100]}")
        try:
            result = self._executor.invoke({"input": full_input})
            output = result.get("output", "No answer generated.")
            logger.info(f"{self.domain} agent completed. Output preview: {str(output)[:100]}")
            return output
        except Exception as e:
            logger.error(f"{self.domain} agent error: {e}", exc_info=True)
            return f"Error in {self.domain} agent: {str(e)}"
