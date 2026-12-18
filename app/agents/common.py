import json
from langchain_core.messages import AIMessage, HumanMessage


def as_text(msg) -> str:
    c = msg.content
    if isinstance(c, str):
        return c
    return "".join(b.get("text", "") for b in c if isinstance(b, dict))


def last_user_text(state) -> str:
    for m in reversed(state["messages"]):
        if isinstance(m, HumanMessage):
            return as_text(m)
    return ""


def recent(state, n: int = 8) -> list:
    msgs = [m for m in state["messages"] if isinstance(m, (HumanMessage, AIMessage))][-n:]
    while msgs and not isinstance(msgs[0], HumanMessage):   # providers require a user-first history
        msgs.pop(0)
    return msgs


def profile_summary(u: dict | None) -> str:
    if not u:
        return "unknown user"
    keep = {k: u.get(k) for k in ("name", "age", "city", "allergies", "conditions", "budget", "insurance_plan")}
    return json.dumps(keep, ensure_ascii=False)
