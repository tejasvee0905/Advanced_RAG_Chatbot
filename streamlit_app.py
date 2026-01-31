import streamlit as st
from streamlit.components.v1 import html
from graph.graph import app
from AIEval.main import AIEvaluator

# Page config
st.set_page_config(page_title="Advanced RAG Chatbot", page_icon="🤖")

# --- Fixed Header and Clear Button ---
col1, col2 = st.columns([0.75, 0.25])
with col1:
    st.markdown(
    """
    <style>
    .fixed-title {
        position: fixed;
        top: 0;
        width: 100%;
        background: linear-gradient(to right, #0052cc, #2684ff);
        color: white;
        padding: 1rem 1.5rem;
        font-family: 'Segoe UI', sans-serif;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.2);
        z-index: 999;
    }
    .spacer {
        margin-top: 6rem;
    }
    </style>

    <div class="fixed-title">
        <h2>🤖 Advanced RAG Chatbot</h2>
        <p>Ask any question and get a smart, contextual response powered by Retrieval-Augmented Generation (RAG).</p>
    </div>
    <div class="spacer"></div>
    """,
    unsafe_allow_html=True,
)

with col2:
    st.markdown("### ")
    if st.button("🧹 Clear Chat"):
        st.session_state["messages"] = []

# --- Initialize Chat History ---
if "messages" not in st.session_state:
    st.session_state["messages"] = []

# --- Chat Input ---
prompt = st.chat_input("Type your question and press Enter...")

# --- Process Prompt ---
if prompt:
    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = app.invoke({"question": prompt})
            except Exception as e:
                response = f"⚠️ Error: {e}"
        st.markdown(str(response))
        st.session_state["messages"].append({"role": "assistant", "content": str(response)})

# --- Render Chat History ---
else:
    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

# --- Auto Scroll to Bottom ---
html("""
<script>
window.scrollTo(0, document.body.scrollHeight);
</script>
""")

# --- Add Evaluator Button ---
eval_col = st.columns([1])[0]
with eval_col:
    if st.button("🧪 Run AI Evaluator", key="eval_btn"):
        # Use last user/assistant message for evaluation
        if len(st.session_state["messages"]) >= 2:
            # Find last user and assistant messages
            user_msg = next((m["content"] for m in reversed(st.session_state["messages"]) if m["role"] == "user"), None)
            assistant_msg = next((m["content"] for m in reversed(st.session_state["messages"]) if m["role"] == "assistant"), None)
            # For demo, use user as question, assistant as response, and user as reference
            evaluator = AIEvaluator()
            with st.spinner("Evaluating response with AI metrics..."):
                try:
                    metrics = evaluator.get_all_metrics(user_msg, assistant_msg, user_msg)
                except Exception:
                    metrics = None
            if metrics:
                st.subheader("AI Evaluation Metrics")
                st.json(metrics)
        else:
            st.warning("Not enough messages to evaluate. Please chat first.")
