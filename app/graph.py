
"""
Supervisor graph:
    router -> (qa | reco | support)* -> compose

Memory = LangGraph checkpointer.
"""

import re
from typing import Literal

from pydantic import BaseModel

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
)

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, END

from app.agents.common import (
    as_text,
    last_user_text,
    recent,
)

from app.agents.qa_agent import qa_node
from app.agents.reco_agent import reco_node
from app.agents.support_agent import support_node

from app.config import EMERGENCY_NUMBERS
from app.llm import get_llm
from app.prompts import BASE, BLEND_PROMPT, ROUTER_PROMPT
from app.state import GraphState


# --------------------------------------------------
# ROUTING CONFIGURATION
# --------------------------------------------------

ORDER = [
    "healthcare_qa",
    "recommendation",
    "support",
]

NODE_OF = {
    "healthcare_qa": "qa",
    "recommendation": "reco",
    "support": "support",
}


# --------------------------------------------------
# EMERGENCY DETECTION
# --------------------------------------------------

EMERGENCY_RE = re.compile(
    r"chest pain|"
    r"can'?t breathe|"
    r"cannot breathe|"
    r"difficulty breathing|"
    r"trouble breathing|"
    r"severe bleeding|"
    r"unconscious|"
    r"face droop|"
    r"slurred speech|"
    r"seizure|"
    r"overdose|"
    r"suicid|"
    r"kill myself|"
    r"coughing (up )?blood|"
    r"anaphyla",
    re.I,
)


# --------------------------------------------------
# ROUTER OUTPUT MODEL
# --------------------------------------------------

class RouteDecision(BaseModel):
    intents: list[
        Literal[
            "healthcare_qa",
            "recommendation",
            "support",
            "chitchat",
        ]
    ]

    is_emergency: bool = False


# --------------------------------------------------
# ROUTER NODE
# --------------------------------------------------

def router_node(state: GraphState) -> dict:
    """
    Understand the user's message and decide
    which agent or agents should handle it.
    """

    text = last_user_text(state)

    # Structured output using JSON Schema.
    decision = get_llm().with_structured_output(
        RouteDecision,
        method="json_schema",
    ).invoke(
        [SystemMessage(ROUTER_PROMPT)]
        + recent(state, 6)
    )

    # Deterministic emergency safety check.
    emergency = (
        bool(EMERGENCY_RE.search(text))
        or decision.is_emergency
    )

    # Preserve the original agent execution order.
    intents = [
        intent
        for intent in ORDER
        if intent in decision.intents
    ]

    if not intents:
        intents = ["chitchat"]

    return {
        "intents": intents,
        "done": [],
        "sections": {},
        "citations": [],
        "emergency": emergency,
        "handoff": False,
    }


# --------------------------------------------------
# NEXT NODE DECISION
# --------------------------------------------------

def next_node(state: GraphState) -> str:
    """
    Select the next agent.

    Emergency requests bypass normal agents.
    """

    if state.get("emergency"):
        return "emergency"

    pending = [
        intent
        for intent in state["intents"]
        if intent in NODE_OF
        and intent not in state["done"]
    ]

    if pending:
        return NODE_OF[pending[0]]

    return "compose"


# --------------------------------------------------
# EMERGENCY NODE
# --------------------------------------------------

def emergency_node(state: GraphState) -> dict:
    """
    Return a fixed emergency response.

    This node does not rely on an LLM response.
    """

    reply = (
        f"🚨 **This could be a medical emergency.** "
        f"Please call emergency services now: "
        f"{EMERGENCY_NUMBERS}, "
        "or go to the nearest hospital. "
        "If someone is with you, ask them to stay with you. "
        "If you're having thoughts of harming yourself, "
        "please contact a local crisis line or emergency "
        "services right away.\n\n"
        "I can help with anything else once you're safe."
    )

    return {
        "reply": reply,
        "messages": [AIMessage(content=reply)],
    }


# --------------------------------------------------
# COMPOSE NODE
# --------------------------------------------------

def compose_node(state: GraphState) -> dict:
    """
    Combine the outputs of selected agents
    into the final response.
    """

    sections = state["sections"]

    # Case 1: No agent section means normal chit-chat.
    if not sections:

        reply = as_text(
            get_llm().invoke(
                [
                    SystemMessage(
                        BASE
                        + "\nGreet and offer help with health "
                        "questions, recommendations or support."
                    )
                ]
                + recent(state)
            )
        )

    # Case 2: Only one agent responded.
    elif len(sections) == 1:

        reply = next(iter(sections.values()))

    # Case 3: Multiple agents responded.
    else:

        body = "\n\n".join(
            f"### {key}\n{value}"
            for key, value in sections.items()
        )

        reply = as_text(
            get_llm().invoke(
                [
                    SystemMessage(BLEND_PROMPT),
                    HumanMessage(content=body),
                ]
            )
        )

    # Add support handoff information if required.
    if state.get("handoff"):
        reply += (
            "\n\n👩‍⚕️ *A human agent has been notified "
            "and will join this chat shortly.*"
        )

    return {
        "reply": reply,
        "messages": [AIMessage(content=reply)],
    }


# --------------------------------------------------
# GRAPH BUILDER
# --------------------------------------------------

def build_graph():
    """
    Build and compile the MediCare supervisor graph.
    """

    graph_builder = StateGraph(GraphState)

    # Register all nodes.
    nodes = [
        ("router", router_node),
        ("qa", qa_node),
        ("reco", reco_node),
        ("support", support_node),
        ("emergency", emergency_node),
        ("compose", compose_node),
    ]

    for name, function in nodes:
        graph_builder.add_node(name, function)

    # Starting point.
    graph_builder.add_edge(START, "router")

    # Conditional routing targets.
    targets = {
        "qa": "qa",
        "reco": "reco",
        "support": "support",
        "emergency": "emergency",
        "compose": "compose",
    }

    # Route after router and each agent.
    for source in (
        "router",
        "qa",
        "reco",
        "support",
    ):
        graph_builder.add_conditional_edges(
            source,
            next_node,
            targets,
        )

    # Final nodes.
    graph_builder.add_edge("emergency", END)
    graph_builder.add_edge("compose", END)

    # Compile with in-memory conversation checkpointing.
    return graph_builder.compile(
        checkpointer=MemorySaver()
    )


# --------------------------------------------------
# GRAPH INSTANCE
# --------------------------------------------------

graph = build_graph()
