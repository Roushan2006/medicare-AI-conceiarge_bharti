from langchain_core.messages import SystemMessage
from app.agents.common import as_text, last_user_text, recent
from app.llm import get_llm
from app.prompts import QA_PROMPT, DISCLAIMER, NO_DATA_MSG
from app.rag.retriever import get_retriever, is_relevant, format_context, attach_citations


def qa_node(state) -> dict:
    hits = get_retriever().search(last_user_text(state), k=4)
    cites: list = []
    if not is_relevant(hits):
        text = NO_DATA_MSG
    else:
        msgs = [SystemMessage(QA_PROMPT.format(ctx=format_context(hits)))] + recent(state)
        text, cites = attach_citations(as_text(get_llm(0.1).invoke(msgs)), hits)
    text += "\n\n" + DISCLAIMER          # appended in code so the guardrail can't be skipped by the LLM
    return {"done": state["done"] + ["healthcare_qa"],
            "sections": {**state["sections"], "healthcare_qa": text},
            "citations": cites}
