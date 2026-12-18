
import os
import uuid

import requests
import streamlit as st


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

API = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000"
).rstrip("/")


# --------------------------------------------------
# PAGE SETTINGS
# --------------------------------------------------

st.set_page_config(
    page_title="MediCare AI Concierge",
    page_icon="🩺",
    layout="wide",
)

st.title("🩺 MediCare AI Concierge")

st.caption(
    "Your AI-powered healthcare assistant"
)


# --------------------------------------------------
# API HELPERS
# --------------------------------------------------

@st.cache_data(ttl=15, show_spinner=False)
def fetch_users(api_url: str):
    """
    Fetch users from FastAPI.
    Cache the result briefly to avoid repeated requests.
    """

    response = requests.get(
        f"{api_url}/users",
        timeout=(5, 30),
    )

    response.raise_for_status()

    users = response.json()

    if not isinstance(users, list):
        raise ValueError(
            "Backend returned an invalid users response."
        )

    return users


def send_chat_message(
    api_url: str,
    user_id: str,
    session_id: str,
    message: str,
):
    """
    Send a chat message to FastAPI.
    """

    response = requests.post(
        f"{api_url}/chat",
        json={
            "user_id": user_id,
            "session_id": session_id,
            "message": message,
        },
        timeout=(5, 300),
    )

    response.raise_for_status()

    return response.json()


# --------------------------------------------------
# LOAD USERS
# --------------------------------------------------

try:

    with st.spinner("Connecting to MediCare backend..."):

        users = fetch_users(API)

except requests.exceptions.ConnectTimeout:

    st.error(
        "Connection timed out. "
        "Check whether FastAPI is running."
    )

    st.stop()

except requests.exceptions.ReadTimeout:

    st.error(
        "The backend did not return users within 30 seconds. "
        "Check the FastAPI terminal and database."
    )

    st.stop()

except requests.exceptions.ConnectionError:

    st.error(
        "Cannot connect to MediCare backend. "
        "Start FastAPI on port 8000."
    )

    st.stop()

except requests.exceptions.HTTPError as error:

    st.error(
        f"Backend HTTP error: {error}"
    )

    st.stop()

except (
    requests.exceptions.RequestException,
    ValueError,
) as error:

    st.error(
        f"Unable to load users: {error}"
    )

    st.stop()


# --------------------------------------------------
# VALIDATE USERS
# --------------------------------------------------

if not users:

    st.warning(
        "No users are available in the database."
    )

    st.stop()


valid_users = [
    user
    for user in users
    if user.get("user_id") and user.get("name")
]


if not valid_users:

    st.error(
        "No valid user records were returned."
    )

    st.stop()


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "sid" not in st.session_state:

    st.session_state.sid = uuid.uuid4().hex


if "history" not in st.session_state:

    st.session_state.history = []


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.header("👤 User Account")

    user_ids = [
        user["user_id"]
        for user in valid_users
    ]

    user_names = {
        user["user_id"]: user["name"]
        for user in valid_users
    }

    uid = st.selectbox(
        "Signed in as",
        options=user_ids,
        format_func=lambda user_id: user_names[user_id],
    )

    st.divider()

    if st.button(
        "➕ New conversation",
        use_container_width=True,
    ):

        st.session_state.sid = uuid.uuid4().hex
        st.session_state.history = []

        st.rerun()

    if st.button(
        "🔄 Refresh users",
        use_container_width=True,
    ):

        fetch_users.clear()

        st.rerun()

    st.divider()

    st.subheader("Example questions")

    st.markdown(
        """
        - What are the signs of vitamin D deficiency?
        - Explain diabetes.
        - Suggest a supplement for fatigue.
        - Where is order ORD-1001?
        - Book a cardiologist.
        - I have severe chest pain.
        """
    )

    st.divider()

    st.caption(
        "MediCare AI Concierge | Demo Application"
    )


# --------------------------------------------------
# CHAT HISTORY
# --------------------------------------------------

for message in st.session_state.history:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("intents"):

            st.caption(
                "Routed to: "
                + ", ".join(message["intents"])
            )


# --------------------------------------------------
# CHAT INPUT
# --------------------------------------------------

prompt = st.chat_input(
    "Ask a health question or request support..."
)


# --------------------------------------------------
# PROCESS MESSAGE
# --------------------------------------------------

if prompt:

    # Display user message.
    st.session_state.history.append(
        {
            "role": "user",
            "content": prompt,
        }
    )

    with st.chat_message("user"):

        st.markdown(prompt)

    # Process assistant response.
    with st.chat_message("assistant"):

        with st.spinner(
            "MediCare AI is thinking..."
        ):

            try:

                data = send_chat_message(
                    api_url=API,
                    user_id=uid,
                    session_id=st.session_state.sid,
                    message=prompt,
                )

                reply = data.get(
                    "reply",
                    "No response received."
                )

                intents = data.get(
                    "intents",
                    []
                )

                # Display reply.
                st.markdown(reply)

                if intents:

                    st.caption(
                        "Routed to: "
                        + ", ".join(intents)
                    )

                if data.get("handoff"):

                    st.warning(
                        "A human support agent has been notified."
                    )

                if data.get("emergency"):

                    st.error(
                        "Emergency detected. "
                        "Please seek immediate medical assistance."
                    )

                # Save assistant response.
                st.session_state.history.append(
                    {
                        "role": "assistant",
                        "content": reply,
                        "intents": intents,
                    }
                )

            except requests.exceptions.ConnectTimeout:

                st.error(
                    "Could not connect to the backend."
                )

            except requests.exceptions.ReadTimeout:

                st.error(
                    "The AI response took too long. "
                    "Check the backend terminal."
                )

            except requests.exceptions.ConnectionError:

                st.error(
                    "Connection to FastAPI was lost."
                )

            except requests.exceptions.HTTPError as error:

                try:
                    detail = error.response.json().get(
                        "detail",
                        error.response.text
                    )
                except Exception:
                    detail = str(error)

                st.error(
                    f"API Error: {detail}"
                )

            except requests.exceptions.RequestException as error:

                st.error(
                    f"Request failed: {error}"
                )

            except Exception as error:

                st.error(
                    f"Unexpected error: {error}"
                )
