import streamlit as st
import anthropic
import json
from datetime import datetime

st.set_page_config(
    page_title="Memory Chatbot",
    page_icon="🧠",
    layout="wide"
)

st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; max-width: 1100px; }

    .memory-panel {
        background: #F5F3FF;
        border: 1px solid #DDD6FE;
        border-radius: 10px;
        padding: 1rem;
        font-size: 0.85rem;
        color: #1F2937;
    }
    .memory-label {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #7C3AED;
        margin-bottom: 6px;
    }
    .fact-chip {
        display: inline-block;
        background: #EDE9FE;
        color: #4C1D95;
        border-radius: 20px;
        padding: 3px 10px;
        font-size: 0.78rem;
        margin: 2px 2px;
    }
    .stChatMessage { border-radius: 10px; }
    .stButton > button {
        border-radius: 8px; font-weight: 600;
        padding: 0.4rem 1rem;
    }
    .token-bar {
        background: #E5E7EB;
        border-radius: 20px;
        height: 6px;
        margin: 4px 0 8px;
        overflow: hidden;
    }
    .token-fill {
        height: 100%;
        border-radius: 20px;
        background: linear-gradient(90deg, #7C3AED, #EC4899);
    }
</style>
""", unsafe_allow_html=True)

# ── API key ───────────────────────────────────────────────────
api_key = ""
if hasattr(st, "secrets"):
    api_key = st.secrets.get("ANTHROPIC_API_KEY", "")
if not api_key:
    api_key = st.sidebar.text_input("🔑 Anthropic API Key", type="password")

# ── Session state defaults ────────────────────────────────────
def init_state():
    defaults = {
        "messages": [],           # full short-term buffer [{role, content}]
        "long_term_summary": "",  # compressed memory of older turns
        "facts": [],              # extracted key facts about the user
        "turn_count": 0,
        "last_compressed_at": 0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()

COMPRESS_EVERY = 8   # compress every N turns
MAX_BUFFER     = 20  # max messages kept in short-term before trim
MODEL_DEFAULT  = "claude-haiku-4-5-20251001"

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    model = st.selectbox("Model", ["claude-haiku-4-5-20251001", "claude-sonnet-4-6"])
    persona = st.selectbox("Persona", [
        "Helpful Assistant",
        "Socratic Tutor",
        "Career Coach",
        "Tech Lead",
        "Nigerian Business Advisor",
    ])
    st.divider()

    # Memory panel
    st.markdown('<div class="memory-label">🧠 Long-Term Memory</div>', unsafe_allow_html=True)
    summary = st.session_state["long_term_summary"]
    if summary:
        st.markdown(
            f'<div class="memory-panel">{summary}</div>',
            unsafe_allow_html=True
        )
    else:
        st.caption("No long-term memory yet — chat for a while.")

    facts = st.session_state["facts"]
    if facts:
        st.markdown('<div class="memory-label" style="margin-top:10px">📌 Key Facts</div>', unsafe_allow_html=True)
        chips = "".join(f'<span class="fact-chip">{f}</span>' for f in facts[:10])
        st.markdown(chips, unsafe_allow_html=True)

    st.divider()

    # Token/buffer usage
    n_msgs = len(st.session_state["messages"])
    pct = min(int(n_msgs / MAX_BUFFER * 100), 100)
    st.markdown(f'<div class="memory-label">Short-term buffer: {n_msgs}/{MAX_BUFFER} msgs</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="token-bar"><div class="token-fill" style="width:{pct}%"></div></div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)
    if col1.button("🗑️ Clear Chat"):
        for k in ["messages","long_term_summary","facts","turn_count","last_compressed_at"]:
            st.session_state[k] = [] if isinstance(st.session_state[k], list) else ("" if isinstance(st.session_state[k], str) else 0)
        st.rerun()
    if col2.button("💾 Save Memory"):
        export = {
            "summary": st.session_state["long_term_summary"],
            "facts": st.session_state["facts"],
            "messages": st.session_state["messages"],
            "exported_at": datetime.now().isoformat(),
        }
        st.download_button(
            "⬇️ Download",
            data=json.dumps(export, indent=2),
            file_name="chat_memory.json",
            mime="application/json"
        )

# ── Persona system prompts ────────────────────────────────────
PERSONAS = {
    "Helpful Assistant":       "You are a helpful, friendly AI assistant with a great memory. Remember details the user shares.",
    "Socratic Tutor":          "You are a Socratic tutor. Guide the user with questions rather than direct answers. Remember their learning progress.",
    "Career Coach":            "You are a professional career coach. Remember the user's goals, skills, and challenges as they share them.",
    "Tech Lead":               "You are an experienced tech lead. Remember the user's stack and project context to give consistent advice.",
    "Nigerian Business Advisor": "You are a savvy Nigerian business advisor who understands the local market. Remember the user's business context.",
}

def build_system(persona_name, summary, facts):
    base = PERSONAS.get(persona_name, PERSONAS["Helpful Assistant"])
    memory_block = ""
    if summary:
        memory_block += f"\n\n## What you remember from earlier in this conversation:\n{summary}"
    if facts:
        memory_block += f"\n\n## Key facts about this user:\n" + "\n".join(f"- {f}" for f in facts)
    return base + memory_block

# ── Compress long-term memory ─────────────────────────────────
def compress_memory(client, messages_to_compress, existing_summary, existing_facts):
    convo_text = "\n".join(
        f"{m['role'].upper()}: {m['content']}" for m in messages_to_compress
    )
    prompt = f"""You are a memory manager for an AI chatbot. Given the conversation below and any existing memory, produce:
1. A concise updated summary (3-5 sentences) of what has been discussed
2. A JSON list of key facts about the USER (name, job, goals, preferences, etc.) — max 10 items

Existing summary: {existing_summary or 'None'}
Existing facts: {json.dumps(existing_facts)}

Conversation to compress:
{convo_text}

Reply in this exact JSON format:
{{"summary": "...", "facts": ["fact1", "fact2"]}}"""

    resp = client.messages.create(
        model=MODEL_DEFAULT,
        max_tokens=512,
        messages=[{"role": "user", "content": prompt}]
    )
    raw = resp.content[0].text.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"): raw = raw[4:]
    data = json.loads(raw.strip())
    return data.get("summary", ""), data.get("facts", [])

# ── Main chat UI ──────────────────────────────────────────────
col_main, col_right = st.columns([2, 1], gap="large")

with col_main:
    st.title("🧠 Memory-Enabled Chatbot")
    st.caption(f"Persona: **{persona}** · Short-term buffer + long-term compression · No frameworks")
    st.divider()

    # Render chat history
    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Chat input
    user_input = st.chat_input("Type a message...")

    if user_input and api_key:
        # Add to buffer
        st.session_state["messages"].append({"role": "user", "content": user_input})
        st.session_state["turn_count"] += 1

        with st.chat_message("user"):
            st.markdown(user_input)

        # Build system prompt with memory
        system = build_system(persona, st.session_state["long_term_summary"], st.session_state["facts"])

        # Trim buffer if too long (keep last MAX_BUFFER messages)
        buffer = st.session_state["messages"][-MAX_BUFFER:]

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                client = anthropic.Anthropic(api_key=api_key)
                resp = client.messages.create(
                    model=model,
                    max_tokens=1024,
                    system=system,
                    messages=buffer
                )
                reply = resp.content[0].text.strip()

        st.session_state["messages"].append({"role": "assistant", "content": reply})

        with st.chat_message("assistant"):
            st.markdown(reply)

        # Auto-compress every N turns
        turns_since = st.session_state["turn_count"] - st.session_state["last_compressed_at"]
        if turns_since >= COMPRESS_EVERY and len(st.session_state["messages"]) > COMPRESS_EVERY:
            with st.spinner("Updating long-term memory..."):
                to_compress = st.session_state["messages"][:-4]  # keep last 4 fresh
                new_summary, new_facts = compress_memory(
                    client, to_compress,
                    st.session_state["long_term_summary"],
                    st.session_state["facts"]
                )
                st.session_state["long_term_summary"] = new_summary
                st.session_state["facts"] = new_facts
                st.session_state["last_compressed_at"] = st.session_state["turn_count"]
                st.session_state["messages"] = st.session_state["messages"][-4:]  # trim old
            st.rerun()

    elif user_input and not api_key:
        st.warning("Add your Anthropic API key in the sidebar.")

with col_right:
    st.markdown("#### How Memory Works")
    st.markdown("""
**Short-term buffer**
Every message you send is kept in a sliding window. The chatbot sees the last 20 messages directly.

---

**Long-term compression**
Every 8 turns, older messages are compressed into a summary + key facts list. This gets injected into the system prompt so the bot "remembers" even after the buffer rolls over.

---

**Key facts**
The compressor extracts structured facts about you (name, job, goals) and keeps them separately for quick recall.

---

**Try it:**
- Tell the bot your name and job
- Ask it questions for a few turns
- After 8 turns, watch the memory panel update
- Clear the buffer — the bot still knows who you are
    """)

    if st.session_state["messages"]:
        st.divider()
        st.markdown(f"**Turns so far:** {st.session_state['turn_count']}")
        next_compress = COMPRESS_EVERY - (st.session_state["turn_count"] - st.session_state["last_compressed_at"])
        if next_compress > 0:
            st.caption(f"Next memory compression in {next_compress} turn(s)")
        else:
            st.caption("Memory compression will run on next message")

# ── Footer ────────────────────────────────────────────────────
st.divider()
st.caption("Built with Claude AI · Day 8 of 15-Day AI Automation Sprint · Short-term buffer + long-term compression")
