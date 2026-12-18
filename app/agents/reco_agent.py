import json
from typing import Literal, Optional
from pydantic import BaseModel, Field
from langchain_core.messages import SystemMessage
from app.agents.common import as_text, last_user_text, profile_summary, recent
from app.db import get_user
from app.llm import get_llm
from app.prompts import RECO_PROMPT
from app.reco.ranker import recommend


class Needs(BaseModel):
    category: Optional[Literal["supplement", "wellness_product", "lab_package", "specialist"]] = Field(
        None, description="Kind of item requested, if clear")
    needs: list[str] = Field(default_factory=list, description="Short health keywords, e.g. ['vitamin d','fatigue']")
    budget_max: Optional[float] = Field(None, description="Max budget in INR if stated")
    city: Optional[str] = None
    allergies_mentioned: list[str] = Field(default_factory=list)


def reco_node(state) -> dict:
    user = get_user(state["user_id"]) or {}
    needs = get_llm(0).with_structured_output(Needs).invoke(
        [SystemMessage("Extract recommendation needs from the conversation.")] + recent(state))
    ranked, excluded, question = recommend(user, needs, last_user_text(state))
    prompt = RECO_PROMPT.format(profile=profile_summary(user), needs=needs.model_dump_json(),
                                ranked=json.dumps(ranked, ensure_ascii=False),
                                excluded=json.dumps(excluded, ensure_ascii=False),
                                question=question or "none")
    text = as_text(get_llm(0.3).invoke([SystemMessage(prompt)] + recent(state)))
    return {"done": state["done"] + ["recommendation"],
            "sections": {**state["sections"], "recommendation": text}}
