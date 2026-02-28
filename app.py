import streamlit as st
import uuid
from logic import build_agent

# -----------------------------------
# Page Configuration
# -----------------------------------

st.set_page_config(
    page_title="AI LinkedIn Post Creator",
    layout="wide"
)

st.title("🧠 AgentFlow AI")
st.write("Built with LangGraph Multi-Agent Architecture")

# -----------------------------------
# Create Agent (Only Once Per Session)
# -----------------------------------

if "agent" not in st.session_state:
    st.session_state.agent = build_agent()

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

agent = st.session_state.agent

# -----------------------------------
# User Inputs
# -----------------------------------

topic = st.text_input("Enter Topic")

tone = st.selectbox(
    "Select Tone",
    ["Professional", "Motivational", "Storytelling", "Casual"]
)

generate = st.button("Generate Post")

# -----------------------------------
# Generate Button Logic
# -----------------------------------

if generate:

    if topic.strip() == "":
        st.warning("Please enter a topic.")
    else:

        config = {
            "configurable": {
                "thread_id": st.session_state.thread_id
            }
        }

        with st.spinner("Generating post using multi-agent system..."):

            result = agent.invoke(
                {
                    "topic": topic,
                    "tone": tone,
                    "messages": []
                },
                config=config
            )

        # -------------------------------
        # Display Results
        # -------------------------------

        st.subheader("✨ Final Improved Post")
        st.write(result["improved_post"])

        st.subheader("⭐ Score")
        st.success(result["score"])

        st.subheader("📜 Workflow History")
        for msg in result["messages"]:
            st.write("-", msg)