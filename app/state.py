from typing import Annotated, TypedDict
from langgraph.graph.message import add_messages


class GraphState(TypedDict, total=False):
    messages: Annotated[list, add_messages]   # shared conversation memory (checkpointed per thread)
    user_id: str
    intents: list[str]
    done: list[str]
    sections: dict          
    citations: list
    emergency: bool
    handoff: bool
    reply: str
