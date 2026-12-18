import json
from langchain_core.messages import SystemMessage, ToolMessage
from app.agents.common import as_text, profile_summary, recent
from app.db import get_user
from app.llm import get_llm
from app.prompts import SUPPORT_PROMPT
from app.tools.support_tools import TOOLS, TOOL_MAP

USER_SCOPED = {"check_order_status", "list_my_orders", "book_appointment", "cancel_appointment", "escalate_to_human"}


def support_node(state) -> dict:
    uid = state["user_id"]
    user = get_user(uid) or {}
    llm = get_llm(0).bind_tools(TOOLS)
    msgs = [SystemMessage(SUPPORT_PROMPT.format(name=user.get("name", "Customer"),
                                                insurance=user.get("insurance_plan", "unknown")))] + recent(state)
    handoff, text = False, ""
    for _ in range(5):                                   # bounded tool-calling loop
        ai = llm.invoke(msgs)
        msgs.append(ai)
        if not ai.tool_calls:
            text = as_text(ai)
            break
        for tc in ai.tool_calls:
            args = dict(tc["args"])
            if tc["name"] in USER_SCOPED:
                args["user_id"] = uid                    # never trust the LLM with identity
            try:
                out = TOOL_MAP[tc["name"]].invoke(args)
            except Exception as e:                       # surface tool errors to the model
                out = {"error": str(e)}
            handoff = handoff or tc["name"] == "escalate_to_human"
            msgs.append(ToolMessage(content=json.dumps(out, default=str), tool_call_id=tc["id"]))
    text = text or "I'm having trouble completing that. Let me connect you with a human agent."
    return {"done": state["done"] + ["support"], "handoff": handoff,
            "sections": {**state["sections"], "support": text}}
