from langgraph.graph import StateGraph, END
from supervisor.state import VelocityState, empty_state
from supervisor.nodes import (
    intake_node,
    ask_user_node,
    plan_node,
    route_node,
    synthesize_node,
    error_handler_node,
    needs_clarification,
    more_steps,
)
from langchain_core.messages import HumanMessage
from config import RECURSION_LIMIT
from logging_config.setup import get_logger

logger = get_logger("supervisor.graph")

_compiled_graph = None


def build_graph():
    global _compiled_graph
    if _compiled_graph is not None:
        return _compiled_graph

    logger.info("Building LangGraph supervisor...")
    workflow = StateGraph(VelocityState)

    # ── Nodes ──────────────────────────────────────────────
    workflow.add_node("intake", intake_node)
    workflow.add_node("ask_user", ask_user_node)
    workflow.add_node("plan", plan_node)
    workflow.add_node("route", route_node)
    workflow.add_node("synthesize", synthesize_node)
    workflow.add_node("error_handler", error_handler_node)

    # ── Entry point ────────────────────────────────────────
    workflow.set_entry_point("intake")

    # ── Edges ──────────────────────────────────────────────
    # After intake: either ask for clarification or proceed to planning
    workflow.add_conditional_edges(
        "intake",
        needs_clarification,
        {"ask_user": "ask_user", "plan": "plan"},
    )

    # Clarification: emit the question and stop (user replies on next invocation)
    workflow.add_edge("ask_user", END)

    # Planning → routing
    workflow.add_edge("plan", "route")

    # Routing loop: keep routing until all steps done
    workflow.add_conditional_edges(
        "route",
        more_steps,
        {"route": "route", "synthesize": "synthesize"},
    )

    # Synthesis → done
    workflow.add_edge("synthesize", END)

    # Error handling
    workflow.add_edge("error_handler", END)

    _compiled_graph = workflow.compile()
    logger.info("LangGraph supervisor compiled successfully.")
    return _compiled_graph


def get_initial_state(user_message: str) -> dict:
    state = empty_state()
    state["messages"] = [HumanMessage(content=user_message)]
    return state


def continue_state(existing_state: dict, new_user_message: str) -> dict:
    """Prepare state for the next turn after a clarification exchange."""
    updated = dict(existing_state)
    # Append new human message; add_messages reducer will handle merging
    updated["messages"] = list(existing_state.get("messages", [])) + [
        HumanMessage(content=new_user_message)
    ]
    # Reset per-turn execution fields but keep gathered_context and intent
    updated["plan"] = []
    updated["current_step_index"] = 0
    updated["agent_results"] = {}
    updated["final_answer"] = None
    updated["thinking_trace"] = []
    updated["error"] = None
    updated["clarification_needed"] = False
    updated["clarification_question"] = ""
    return updated


def run_graph(state: dict) -> dict:
    graph = build_graph()
    logger.info("Invoking LangGraph...")
    try:
        result = graph.invoke(state, config={"recursion_limit": RECURSION_LIMIT})
        return result
    except Exception as e:
        logger.error(f"Graph execution error: {e}", exc_info=True)
        from langchain_core.messages import AIMessage
        error_msg = f"System error: {str(e)}"
        state["final_answer"] = error_msg
        state["messages"] = list(state.get("messages", [])) + [AIMessage(content=error_msg)]
        state["error"] = str(e)
        return state
