
import logging

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from langchain_core.messages import HumanMessage

from app.db import (
    get_user,
    init_db,
    list_users,
)

from app.graph import graph


# --------------------------------------------------
# LOGGING
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# APPLICATION LIFESPAN
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Initialize the database when FastAPI starts.
    """

    logger.info("Starting MediCare AI Concierge...")

    try:
        init_db()
        logger.info("Database initialized successfully.")

    except Exception:
        logger.exception("Database initialization failed.")
        raise

    yield

    logger.info("MediCare AI Concierge stopped.")


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="MediCare AI Concierge",
    description="AI-powered healthcare assistance and support system.",
    version="1.0.0",
    lifespan=lifespan,
)


# --------------------------------------------------
# REQUEST MODELS
# --------------------------------------------------

class ChatIn(BaseModel):
    user_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    message: str = Field(min_length=1)


# --------------------------------------------------
# RESPONSE MODELS
# --------------------------------------------------

class ChatOut(BaseModel):
    reply: str
    intents: list[str] = []
    citations: list[dict] = []
    handoff: bool = False
    emergency: bool = False


# --------------------------------------------------
# ROOT ENDPOINT
# --------------------------------------------------

@app.get("/")
def root():
    return {
        "application": "MediCare AI Concierge",
        "status": "running",
        "docs": "/docs",
    }


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/health")
def health():

    return {
        "status": "ok",
        "application": "MediCare AI Concierge",
    }


# --------------------------------------------------
# GET USERS
# --------------------------------------------------

@app.get("/users")
def users():
    """
    Return users for the Streamlit interface.
    """

    try:

        result = list_users()

        logger.info(
            "Users endpoint returned %s users.",
            len(result)
        )

        return result

    except Exception as error:

        logger.exception("Unable to retrieve users.")

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve users from database."
        ) from error


# --------------------------------------------------
# CHAT ENDPOINT
# --------------------------------------------------

@app.post("/chat", response_model=ChatOut)
def chat(body: ChatIn):
    """
    Process a user message through the LangGraph supervisor.
    """

    message = body.message.strip()

    if not message:
        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty."
        )

    # Verify user.
    try:

        user = get_user(body.user_id)

    except Exception as error:

        logger.exception("User lookup failed.")

        raise HTTPException(
            status_code=500,
            detail="Unable to verify user."
        ) from error

    if not user:

        raise HTTPException(
            status_code=404,
            detail="Unknown user."
        )

    # LangGraph conversation configuration.
    config = {
        "configurable": {
            "thread_id": (
                f"{body.user_id}:{body.session_id}"
            )
        }
    }

    # Run supervisor graph.
    try:

        logger.info(
            "Processing chat for user %s.",
            body.user_id
        )

        output = graph.invoke(
            {
                "messages": [
                    HumanMessage(content=message)
                ],
                "user_id": body.user_id,
            },
            config=config,
        )

        logger.info(
            "Chat completed for user %s.",
            body.user_id
        )

        return ChatOut(
            reply=output.get(
                "reply",
                "Sorry, I could not generate a response."
            ),
            intents=output.get("intents", []),
            citations=output.get("citations", []),
            handoff=output.get("handoff", False),
            emergency=output.get("emergency", False),
        )

    except Exception as error:

        logger.exception("Chat processing failed.")

        raise HTTPException(
            status_code=500,
            detail="The AI assistant could not process your request."
        ) from error
