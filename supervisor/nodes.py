import json
import re
import openai
from langchain_core.messages import HumanMessage, AIMessage
from supervisor.state import VelocityState
from supervisor.prompts import (
    SUPERVISOR_SYSTEM_PROMPT,
    INTENT_DETECTION_PROMPT,
    PLANNING_PROMPT,
    CLARIFICATION_PROMPT,
    SYNTHESIS_PROMPT,
    ERROR_RESPONSE,
)
from config import MODEL_NAME, OPENROUTER_API_KEY, OPENROUTER_BASE_URL
from logging_config.setup import get_logger

logger = get_logger("supervisor.nodes")
llm_logger = get_logger("llm")

_client = None


def _get_client() -> openai.OpenAI:
    global _client
    if _client is None:
        _client = openai.OpenAI(
            api_key=OPENROUTER_API_KEY,
            base_url=OPENROUTER_BASE_URL,
        )
    return _client


def _call_claude(system: str, user: str, max_tokens: int = 1024) -> str:
    client = _get_client()
    llm_logger.debug(
        "supervisor_llm_start",
        extra={"extra_data": {"event": "llm_start", "component": "supervisor", "prompt_preview": user[:200]}},
    )
    response = client.chat.completions.create(
        model=MODEL_NAME,
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    text = response.choices[0].message.content.strip()
    llm_logger.debug(
        "supervisor_llm_end",
        extra={"extra_data": {"event": "llm_end", "component": "supervisor", "response_preview": text[:300]}},
    )
    return text


def _extract_json(text: str):
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"```(?:json)?\s*([\[\{].*?[\]\}])\s*```", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except Exception:
            pass
    match = re.search(r"([\[\{].*[\]\}])", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except Exception:
            pass
    raise ValueError(f"Cannot parse JSON from: {text[:300]}")


def _build_conversation_text(messages: list) -> str:
    parts = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            parts.append(f"User: {msg.content}")
        elif isinstance(msg, AIMessage):
            parts.append(f"Assistant: {msg.content}")
    return "\n".join(parts)


def _get_latest_human_message(messages: list) -> str:
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            return msg.content
    return ""


# ─── Node: intake ──────────────────────────────────────────────────────────────

def intake_node(state: VelocityState) -> dict:
    logger.info("Intake node: analyzing user intent")
    messages = state.get("messages", [])
    latest_msg = _get_latest_human_message(messages)
    conversation_text = _build_conversation_text(messages[:-1]) if len(messages) > 1 else "(first message)"
    existing_context = state.get("gathered_context", {})

    prompt = INTENT_DETECTION_PROMPT.format(
        conversation_text=conversation_text,
        latest_message=latest_msg,
    )

    trace = list(state.get("thinking_trace", []))
    trace.append(f"🔍 Analyzing: \"{latest_msg[:80]}\"")

    try:
        raw = _call_claude(SUPERVISOR_SYSTEM_PROMPT, prompt, max_tokens=512)
        data = _extract_json(raw)

        intent = data.get("intent", "User query")
        domains = data.get("domains", [])
        ready = bool(data.get("ready", False))
        missing = data.get("missing_slots", [])
        new_context = data.get("gathered_context", {})

        merged_context = {**existing_context, **new_context}

        if ready:
            trace.append(f"✅ Intent understood: {intent}")
            trace.append(f"📌 Domains: {', '.join(domains)}")
        else:
            trace.append(f"❓ Needs clarification: {missing}")

        logger.info(f"Intake result: ready={ready}, domains={domains}, intent={intent[:80]}")

        return {
            "intent": intent,
            "clarification_needed": not ready,
            "clarification_question": "",
            "gathered_context": merged_context,
            "thinking_trace": trace,
            "error": None,
        }

    except Exception as e:
        logger.error(f"Intake node error: {e}", exc_info=True)
        trace.append(f"⚠️ Intent analysis failed, requesting clarification")
        return {
            "intent": "Unknown",
            "clarification_needed": True,
            "clarification_question": "",
            "gathered_context": existing_context,
            "thinking_trace": trace,
            "error": str(e),
        }


# ─── Node: ask_user ────────────────────────────────────────────────────────────

def ask_user_node(state: VelocityState) -> dict:
    logger.info("Ask-user node: generating clarifying question")
    latest_msg = _get_latest_human_message(state.get("messages", []))
    existing_context = state.get("gathered_context", {})
    trace = list(state.get("thinking_trace", []))

    # Determine missing slots from context
    missing_slots_hint = existing_context.get("_missing_slots", [])
    if not missing_slots_hint:
        missing_slots_hint = ["more details about your question"]

    try:
        question_text = _call_claude(
            "You are a helpful assistant asking a clarifying question. Return ONLY the question, no preamble.",
            CLARIFICATION_PROMPT.format(
                user_message=latest_msg,
                missing_slots=", ".join(str(s) for s in missing_slots_hint),
            ),
            max_tokens=200,
        )
    except Exception as e:
        logger.warning(f"Clarification generation failed: {e}")
        question_text = "Could you please provide more details about your question? (e.g., which domain — health, finance, sports, or gaming?)"

    trace.append(f"💬 Asking: {question_text[:100]}")
    logger.info(f"Clarifying question: {question_text[:100]}")

    return {
        "clarification_question": question_text,
        "clarification_needed": False,
        "messages": [AIMessage(content=question_text)],
        "thinking_trace": trace,
    }


# ─── Node: plan ────────────────────────────────────────────────────────────────

def plan_node(state: VelocityState) -> dict:
    logger.info("Plan node: creating execution plan")
    intent = state.get("intent", "User query")
    context = state.get("gathered_context", {})
    messages = state.get("messages", [])
    trace = list(state.get("thinking_trace", []))

    conv_summary = _build_conversation_text(messages[-6:])  # last 6 messages for context

    try:
        raw = _call_claude(
            SUPERVISOR_SYSTEM_PROMPT,
            PLANNING_PROMPT.format(
                intent=intent,
                context_json=json.dumps(context, indent=2),
                conversation_summary=conv_summary,
            ),
            max_tokens=1024,
        )
        plan_data = _extract_json(raw)
        if not isinstance(plan_data, list):
            plan_data = [plan_data] if isinstance(plan_data, dict) else []

        # Normalize plan entries
        plan = []
        for i, step in enumerate(plan_data):
            plan.append({
                "step_id": step.get("step_id", i + 1),
                "domain": str(step.get("domain", "health")).lower(),
                "sub_query": str(step.get("sub_query", intent)),
                "status": "pending",
                "result": None,
            })

        steps_summary = ", ".join(f"{s['domain']}({s['step_id']})" for s in plan)
        trace.append(f"📋 Plan: {steps_summary}")
        logger.info(f"Plan created: {len(plan)} steps — {steps_summary}")

        return {
            "plan": plan,
            "current_step_index": 0,
            "agent_results": {},
            "thinking_trace": trace,
        }

    except Exception as e:
        logger.error(f"Plan node error: {e}", exc_info=True)
        # Fallback: create a single step based on intent
        fallback_domain = "health"
        for domain in ["finance", "sports", "videogames", "health"]:
            if domain in (intent or "").lower():
                fallback_domain = domain
                break
        trace.append(f"⚠️ Planning failed, falling back to {fallback_domain}")
        fallback_plan = [{
            "step_id": 1,
            "domain": fallback_domain,
            "sub_query": _get_latest_human_message(messages),
            "status": "pending",
            "result": None,
        }]
        return {
            "plan": fallback_plan,
            "current_step_index": 0,
            "agent_results": {},
            "thinking_trace": trace,
            "error": str(e),
        }


# ─── Node: route ───────────────────────────────────────────────────────────────

def route_node(state: VelocityState) -> dict:
    from agents import DOMAIN_AGENTS

    plan = state.get("plan", [])
    idx = state.get("current_step_index", 0)
    trace = list(state.get("thinking_trace", []))
    agent_results = dict(state.get("agent_results", {}))
    context = state.get("gathered_context", {})

    if idx >= len(plan):
        logger.warning("Route node called with no remaining steps.")
        return {"current_step_index": idx, "thinking_trace": trace}

    step = plan[idx]
    domain = step["domain"]
    sub_query = step["sub_query"]

    trace.append(f"🤖 Calling {domain} agent: \"{sub_query[:60]}...\"")
    logger.info(f"Routing to {domain} agent (step {idx + 1}/{len(plan)}): {sub_query[:80]}")

    # Mark step as running
    updated_plan = list(plan)
    updated_plan[idx] = {**step, "status": "running"}

    agent_class = DOMAIN_AGENTS.get(domain)
    if agent_class is None:
        error_msg = f"No agent found for domain: {domain}"
        logger.error(error_msg)
        updated_plan[idx] = {**step, "status": "failed", "result": error_msg}
        agent_results[domain] = f"ERROR: {error_msg}"
        trace.append(f"❌ {domain} agent not found")
        return {
            "plan": updated_plan,
            "current_step_index": idx + 1,
            "agent_results": agent_results,
            "thinking_trace": trace,
        }

    try:
        agent = agent_class()
        result = agent.run(sub_query, context)
        updated_plan[idx] = {**step, "status": "done", "result": result[:200]}
        agent_results[domain] = result
        trace.append(f"✅ {domain} agent completed")
        logger.info(f"{domain} agent result: {result[:100]}")
    except Exception as e:
        error_msg = f"Agent error: {str(e)}"
        logger.error(f"{domain} agent failed: {e}", exc_info=True)
        updated_plan[idx] = {**step, "status": "failed", "result": error_msg}
        agent_results[domain] = f"ERROR: {error_msg}"
        trace.append(f"❌ {domain} agent failed: {str(e)[:60]}")

    return {
        "plan": updated_plan,
        "current_step_index": idx + 1,
        "agent_results": agent_results,
        "thinking_trace": trace,
    }


# ─── Node: synthesize ──────────────────────────────────────────────────────────

def synthesize_node(state: VelocityState) -> dict:
    logger.info("Synthesize node: composing final answer")
    messages = state.get("messages", [])
    agent_results = state.get("agent_results", {})
    plan = state.get("plan", [])
    trace = list(state.get("thinking_trace", []))

    user_question = _get_latest_human_message(messages)

    results_parts = []
    for step in plan:
        domain = step["domain"]
        result = agent_results.get(domain, "No result.")
        results_parts.append(f"--- {domain.upper()} AGENT RESULT ---\n{result}")
    results_text = "\n\n".join(results_parts) if results_parts else "No domain results available."

    trace.append("📝 Synthesizing final answer...")

    try:
        final_answer = _call_claude(
            "You are a helpful assistant synthesizing information for a user. Write clearly and helpfully.",
            SYNTHESIS_PROMPT.format(
                user_question=user_question,
                results_text=results_text,
            ),
            max_tokens=2048,
        )
        trace.append("✅ Answer ready")
        logger.info("Synthesis complete.")
        return {
            "final_answer": final_answer,
            "messages": [AIMessage(content=final_answer)],
            "thinking_trace": trace,
        }
    except Exception as e:
        logger.error(f"Synthesis failed: {e}", exc_info=True)
        fallback = "\n\n".join(
            f"**{domain.title()} Results:**\n{res}"
            for domain, res in agent_results.items()
        ) or ERROR_RESPONSE
        trace.append(f"⚠️ Synthesis failed, using raw results")
        return {
            "final_answer": fallback,
            "messages": [AIMessage(content=fallback)],
            "thinking_trace": trace,
            "error": str(e),
        }


# ─── Node: error_handler ───────────────────────────────────────────────────────

def error_handler_node(state: VelocityState) -> dict:
    error = state.get("error", "Unknown error")
    logger.error(f"Error handler triggered: {error}")
    message = f"I'm sorry, I encountered an error while processing your request.\n\n**Error details:** {error}\n\nPlease try again or rephrase your question."
    return {
        "final_answer": message,
        "messages": [AIMessage(content=message)],
        "thinking_trace": list(state.get("thinking_trace", [])) + [f"❌ Error: {error}"],
    }


# ─── Routing conditions ────────────────────────────────────────────────────────

def needs_clarification(state: VelocityState) -> str:
    return "ask_user" if state.get("clarification_needed", False) else "plan"


def more_steps(state: VelocityState) -> str:
    plan = state.get("plan", [])
    idx = state.get("current_step_index", 0)
    return "route" if idx < len(plan) else "synthesize"
