from typing import TypedDict, Annotated, Optional
from langgraph.graph.message import add_messages


class StepPlan(TypedDict):
    step_id: int
    domain: str        # "health" | "finance" | "sports" | "videogames"
    sub_query: str     # Full, self-contained question for the domain agent
    status: str        # "pending" | "running" | "done" | "failed"
    result: Optional[str]


class VelocityState(TypedDict):
    # Conversation history — append-only via add_messages reducer
    messages: Annotated[list, add_messages]

    # Supervisor intent / context gathering
    intent: Optional[str]
    clarification_needed: bool
    clarification_question: str
    gathered_context: dict        # Accumulated slot values across turns

    # Execution plan
    plan: list                    # List of StepPlan dicts
    current_step_index: int       # Pointer into plan[]

    # Results
    agent_results: dict           # {domain: result_text}
    final_answer: Optional[str]

    # Debug / UI transparency
    thinking_trace: list          # Reasoning steps shown in UI expander

    # Error handling
    error: Optional[str]


def empty_state() -> dict:
    return {
        "messages": [],
        "intent": None,
        "clarification_needed": False,
        "clarification_question": "",
        "gathered_context": {},
        "plan": [],
        "current_step_index": 0,
        "agent_results": {},
        "final_answer": None,
        "thinking_trace": [],
        "error": None,
    }
