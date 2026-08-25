import os
import re
import io
import base64
import uuid
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv
from groq import Groq

st.set_page_config(page_title="Pinky AI", page_icon="🌸", layout="wide", initial_sidebar_state="expanded")
load_dotenv()

# --------------------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------------------

APP_NAME = "Pinky AI"

DEFAULT_SYSTEM_PROMPT = """You are Pinky AI, an intelligent, helpful and friendly AI assistant.
Give accurate answers, use Markdown when useful, explain difficult topics clearly,
and provide complete working code when appropriate. Be concise for simple questions
and detailed for complex questions.
When providing Mermaid flowcharts or diagrams (```mermaid), strictly format node labels with double quotes on a single line, using <br/> for line breaks, e.g., A["Step (details)"]. Put graph headers like graph TD on their own line."""

PERSONALITIES = {
    "Balanced": DEFAULT_SYSTEM_PROMPT,
    "Tutor": "You are Pinky AI, a patient expert tutor. Teach step by step, use examples, and check assumptions.",
    "Coder": "You are Pinky AI, an expert software engineer. Prioritize correct, complete, practical code and explain how to run it.",
    "Creative": "You are Pinky AI, a creative brainstorming partner. Generate original ideas while staying useful and structured.",
}

# Friendly display names -> underlying model ids (no third-party branding shown in the UI)
MODEL_CATALOG = {
    "Pinky Fast": "llama-3.1-8b-instant",
    "Pinky Smart": "llama-3.3-70b-versatile",
    "Pinky Vision": "meta-llama/llama-4-scout-17b-16e-instruct",
    "Pinky Vision Pro": "meta-llama/llama-4-maverick-17b-128e-instruct",
    "Pinky Reasoning": "openai/gpt-oss-120b",
    "Pinky Omni": "qwen/qwen3.6-27b",
    "Pinky Agent": "groq/compound",
}
DEFAULT_MODEL_LABEL = "Pinky Smart"

# Models capable of understanding images (underlying ids)
VISION_MODEL_IDS = {
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "meta-llama/llama-4-maverick-17b-128e-instruct",
    "qwen/qwen3.6-27b",
}
VISION_FALLBACK_ID = "meta-llama/llama-4-scout-17b-16e-instruct"

TRANSCRIBE_MODEL_ID = "whisper-large-v3-turbo"


def get_api_key():
    try:
        if "PINKY" in st.secrets:
            return st.secrets["PINKY"]
    except Exception:
        pass
    return os.getenv("PINKY")


API_KEY = get_api_key()
if not API_KEY:
    st.error("Pinky AI needs an API key to run.")
    st.code("PINKY=your_api_key_here", language="bash")
    st.stop()


@st.cache_resource
def get_client(key):
    return Groq(api_key=key)


client = get_client(API_KEY)


@st.cache_data(ttl=3600)
def fetch_available_model_ids():
    try:
        raw_models = [m.id for m in client.models.list().data]
        excluded = ("whisper", "guard", "tts", "speech", "audio", "canopylabs", "orpheus")
        return {m for m in raw_models if not any(x in m.lower() for x in excluded)}
    except Exception:
        return set(MODEL_CATALOG.values())


def visible_model_labels():
    available = fetch_available_model_ids()
    labels = [label for label, mid in MODEL_CATALOG.items() if mid in available]
    if not labels:
        labels = list(MODEL_CATALOG.keys())
    return labels


# --------------------------------------------------------------------------------------
# Mermaid sanitizer (unchanged behaviour, kept from the original app)
# --------------------------------------------------------------------------------------

def fix_mermaid_syntax(text: str) -> str:
    """Sanitize mermaid code blocks to ensure node labels with parentheses or special chars are quoted."""
    if not text or "```mermaid" not in text:
        return text

    def process_block(match):
        code = match.group(1).strip()

        code = re.sub(
            r'^(graph\s+[A-Za-z]+|flowchart\s+[A-Za-z]+|sequenceDiagram|classDiagram|stateDiagram|gantt|pie|erDiagram)[\s;]+([A-Za-z0-9_\-]+)',
            r'\1\n\2',
            code,
            flags=re.IGNORECASE
        )

        code = re.sub(r'(\|[^\n|]+\|)\s*([A-Za-z0-9_\-]+\s*(?:-->|---|==>))', r'\1\n\2', code)

        lines = []
        for line in code.split("\n"):
            line_str = line.strip()
            if re.search(r'(?:-->|---|==>)\s*\|[^|\n]+\|\s*$', line_str):
                line_str = re.sub(r'\s*(?:-->|---|==>)\s*\|[^|\n]+\|\s*$', '', line_str)
            lines.append(line_str)
        code = "\n".join(lines)

        def quote_label(m):
            node_id = m.group(1)
            bracket_type = m.group(2)
            content = m.group(3).strip()
            close_bracket = "]" if bracket_type == "[" else (")" if bracket_type == "(" else "}")

            content = content.replace("\n", "<br/>")
            if (content.startswith('"') and content.endswith('"')) or (content.startswith("'") and content.endswith("'")):
                return f'{node_id}{bracket_type}{content}{close_bracket}'

            safe_content = content.replace('"', '\\"')
            return f'{node_id}{bracket_type}"{safe_content}"{close_bracket}'

        code = re.sub(r'(\b[A-Za-z0-9_\-]+)(\[\s*)(.*?)(\s*\])', quote_label, code, flags=re.DOTALL)
        code = re.sub(r'(\b[A-Za-z0-9_\-]+)(\(\s*)(.*?)(\s*\))', quote_label, code, flags=re.DOTALL)
        code = re.sub(r'(\b[A-Za-z0-9_\-]+)(\{\s*)(.*?)(\s*\})', quote_label, code, flags=re.DOTALL)

        return "```mermaid\n" + code + "\n```"

    return re.sub(r"```mermaid\s*\n(.*?)```", process_block, text, flags=re.DOTALL)


# --------------------------------------------------------------------------------------
# Flower petal logo (pure SVG, no external assets)
# --------------------------------------------------------------------------------------

def flower_logo_svg(size=40, gradient_id="petalGrad"):
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 100 100" xmlns="http://www.w3.org/2000/svg">'
        f'<defs><linearGradient id="{gradient_id}" x1="0%" y1="0%" x2="100%" y2="100%">'
        f'<stop offset="0%" stop-color="#8ab4f8"/><stop offset="50%" stop-color="#c58af9"/><stop offset="100%" stop-color="#ff8ab5"/>'
        f'</linearGradient></defs>'
        f'<g transform="translate(50,50)"><g>'
        f'<ellipse rx="16" ry="30" cx="0" cy="-26" fill="url(#{gradient_id})" opacity="0.95"/>'
        f'<ellipse rx="16" ry="30" cx="0" cy="-26" fill="url(#{gradient_id})" opacity="0.95" transform="rotate(72)"/>'
        f'<ellipse rx="16" ry="30" cx="0" cy="-26" fill="url(#{gradient_id})" opacity="0.95" transform="rotate(144)"/>'
        f'<ellipse rx="16" ry="30" cx="0" cy="-26" fill="url(#{gradient_id})" opacity="0.95" transform="rotate(216)"/>'
        f'<ellipse rx="16" ry="30" cx="0" cy="-26" fill="url(#{gradient_id})" opacity="0.95" transform="rotate(288)"/>'
        f'</g><circle r="12" fill="#131314"/><circle r="7" fill="url(#{gradient_id})"/></g></svg>'
    )


# --------------------------------------------------------------------------------------
# State helpers
# --------------------------------------------------------------------------------------

def new_chat():
    chat = {
        "id": str(uuid.uuid4()),
        "title": "New chat",
        "messages": [],  # each: {role, content, images(optional list of data-uri)}
        "created_at": datetime.now().isoformat(),
    }
    st.session_state.chats.insert(0, chat)
    st.session_state.active_chat_id = chat["id"]


def init_state():
    if "chats" not in st.session_state:
        st.session_state.chats = []
    if "active_chat_id" not in st.session_state:
        new_chat()
    if "model_label" not in st.session_state:
        labels = visible_model_labels()
        st.session_state.model_label = DEFAULT_MODEL_LABEL if DEFAULT_MODEL_LABEL in labels else labels[0]
    if "temperature" not in st.session_state:
        st.session_state.temperature = 0.7
    if "system_prompt" not in st.session_state:
        st.session_state.system_prompt = DEFAULT_SYSTEM_PROMPT
    if "personality_name" not in st.session_state:
        st.session_state.personality_name = "Balanced"
    if "search_chats" not in st.session_state:
        st.session_state.search_chats = ""
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None
    if "pending_images" not in st.session_state:
        st.session_state.pending_images = []


def active_chat():
    for chat in st.session_state.chats:
        if chat["id"] == st.session_state.active_chat_id:
            return chat
    new_chat()
    return st.session_state.chats[0]


def make_title(text):
    text = " ".join((text or "").strip().split())
    if not text:
        text = "Image conversation"
    return text[:42] + ("..." if len(text) > 42 else "")


def delete_chat(chat_id):
    st.session_state.chats = [c for c in st.session_state.chats if c["id"] != chat_id]
    if not st.session_state.chats:
        new_chat()
    elif st.session_state.active_chat_id == chat_id:
        st.session_state.active_chat_id = st.session_state.chats[0]["id"]


def export_current_chat():
    chat = active_chat()
    lines = [f"# {chat['title']}", ""]
    for msg in chat["messages"]:
        who = "You" if msg["role"] == "user" else APP_NAME
        lines += [f"## {who}", msg.get("content", ""), ""]
    return "\n".join(lines)


def image_to_data_uri(uploaded_file):
    raw = uploaded_file.getvalue()
    mime = uploaded_file.type or "image/png"
    b64 = base64.b64encode(raw).decode("utf-8")
    return f"data:{mime};base64,{b64}"


def build_api_messages(chat):
    api_messages = [{"role": "system", "content": st.session_state.system_prompt}]
    for msg in chat["messages"]:
        if msg["role"] == "user" and msg.get("images"):
            content = [{"type": "text", "text": msg.get("content") or "Describe this image."}]
            for uri in msg["images"]:
                content.append({"type": "image_url", "image_url": {"url": uri}})
            api_messages.append({"role": "user", "content": content})
        else:
            api_messages.append({"role": msg["role"], "content": msg.get("content", "")})
    return api_messages


def transcribe_audio(audio_bytes, filename="voice.wav"):
    try:
        result = client.audio.transcriptions.create(
            file=(filename, audio_bytes),
            model=TRANSCRIBE_MODEL_ID,
        )
        return result.text
    except Exception as e:
        st.toast(f"Couldn't transcribe audio: {e}")
        return None


init_state()

# --------------------------------------------------------------------------------------
# Styling — ChatGPT-shaped chrome, Pinky-flower brand colors
# --------------------------------------------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Outfit:wght@600;700;800&display=swap');

html, body, [class*="css"] { font-family: Inter, sans-serif; }
.stApp { background:#141416; color:#ececec; }
.block-container { max-width: 760px; padding-top: 1.2rem; padding-bottom: 9.5rem; }

/* Sidebar — Premium dark theme */
section[data-testid="stSidebar"] { background:#0f0f11; border-right: 1px solid #232328; }
section[data-testid="stSidebar"] .block-container { padding-top: 1.2rem; padding-bottom: 1.2rem; }
.brand-row { display:flex; align-items:center; gap:.65rem; margin: .2rem 0 1.4rem; padding: 0 .2rem; }
.brand-name { font-family: Outfit, sans-serif; font-size: 1.35rem; font-weight: 800; letter-spacing:-.4px; }
.brand-name span { background: linear-gradient(90deg,#8ab4f8,#c58af9,#ff8ab5); -webkit-background-clip:text; -webkit-text-fill-color:transparent; }

/* Sidebar buttons */
section[data-testid="stSidebar"] .stButton button {
    background: transparent; border: 1px solid transparent; color:#d1d5db;
    text-align:left; border-radius: 12px; font-size:.88rem; padding: .55rem .75rem;
    transition: all 0.18s ease;
}
section[data-testid="stSidebar"] .stButton button:hover { background:#222227; border-color:#2e2e36; color:#ffffff; }

/* New chat pill button */
div[data-testid="stSidebar"] div[data-testid="stButton"]:first-of-type button {
    border-radius: 999px !important;
    border: 1.5px solid rgba(255, 255, 255, 0.3) !important;
    background: rgba(255, 255, 255, 0.06) !important;
    font-weight: 600 !important;
    color: #ffffff !important;
    padding: 0.6rem 1.1rem !important;
    box-shadow: 0 2px 10px rgba(0,0,0,0.25);
}
div[data-testid="stSidebar"] div[data-testid="stButton"]:first-of-type button:hover {
    border-color: #ffffff !important;
    background: rgba(255, 255, 255, 0.14) !important;
}

/* Sidebar search box */
div[data-testid="stSidebar"] div[data-testid="stTextInput"] input {
    background: #1a1a1e !important;
    border: 1px solid #2d2d34 !important;
    border-radius: 14px !important;
    color: #e5e7eb !important;
    font-size: 0.88rem !important;
    padding: 0.5rem 0.8rem !important;
}
div[data-testid="stSidebar"] div[data-testid="stTextInput"] input:focus {
    border-color: #8ab4f8 !important;
    box-shadow: 0 0 8px rgba(138, 180, 248, 0.25) !important;
}

/* Scrollable Settings popover body */
div[data-testid="stPopoverBody"] {
    max-height: 480px !important;
    overflow-y: auto !important;
    border-radius: 18px !important;
    border: 1px solid #383842 !important;
    background: #1a1a1e !important;
    padding: 1.1rem !important;
    box-shadow: 0 8px 32px rgba(0,0,0,0.45) !important;
}

/* Chat message rows */
div[data-testid="stChatMessage"] { background: transparent; padding: 1rem 0; border:none; }
div[data-testid="stChatMessageContent"] { line-height: 1.68; font-size: 1rem; }

/* Welcome hero */
.welcome { padding: 4.5rem .5rem 2.5rem; text-align:center; }
.welcome h1 { font-family: Outfit, sans-serif; font-size: clamp(2.2rem,4.8vw,3.6rem); letter-spacing:-1.5px; margin:.8rem 0 0; }
.grad { background: linear-gradient(90deg,#8ab4f8,#c58af9,#ff8ab5); -webkit-background-clip:text; -webkit-text-fill-color:transparent; }
.welcome p { font-size: 1.1rem; color:#9ca3af; margin-top:.5rem; }

/* Bottom container wrapper — Single seamless 680px pill capsule */
html body .stApp div[data-testid="stBottom"] {
    background: transparent !important;
    padding-bottom: 0.8rem !important;
}

html body .stApp div[data-testid="stBottomBlockContainer"] {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
    max-width: 100% !important;
    width: 100% !important;
}

/* Single Outer Pill Capsule */
html body .stApp div[data-testid="stBottom"] div[data-testid="stHorizontalBlock"] {
    position: relative !important;
    width: 680px !important;
    max-width: 92vw !important;
    margin: 0 auto !important;
    background: #1c1c20 !important;
    border: 1.5px solid #ffffff !important;
    border-radius: 999px !important;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.45) !important;
    padding: 0 44px 0 10px !important;
    height: 48px !important;
    min-height: 48px !important;
    max-height: 48px !important;
    box-sizing: border-box !important;
    display: flex !important;
    align-items: center !important;
    justify-content: space-between !important;
    flex-direction: row !important;
    gap: 0.15rem !important;
}

/* Force all inner children & containers to be position static, borderless, & background transparent */
html body .stApp div[data-testid="stBottom"] div[data-testid="stHorizontalBlock"] *,
html body .stApp div[data-testid="stBottom"] [data-testid="stChatInput"],
html body .stApp div[data-testid="stBottom"] [data-testid="stChatInput"] > div,
html body .stApp div[data-testid="stBottom"] [data-testid="stChatInputTextAreaContainer"] {
    position: static !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    outline: none !important;
}

/* Flex layout for columns */
html body .stApp div[data-testid="stBottom"] div[data-testid="column"] {
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    height: 100% !important;
    margin: 0 !important;
    padding: 0 !important;
}

html body .stApp div[data-testid="stBottom"] div[data-testid="column"]:nth-child(2) {
    flex: 1 1 auto !important;
    min-width: 0 !important;
}

/* Popover buttons — Clean, borderless text */
html body .stApp div[data-testid="stBottom"] div[data-testid="stPopover"] {
    display: flex !important;
    align-items: center !important;
    margin: 0 !important;
    padding: 0 !important;
    height: 100% !important;
}

html body .stApp div[data-testid="stBottom"] div[data-testid="stPopover"] > button,
html body .stApp div[data-testid="stBottom"] button[kind="header"] {
    border: none !important;
    outline: none !important;
    background: transparent !important;
    color: #e5e7eb !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    padding: 0 0.45rem !important;
    height: 30px !important;
    min-height: 30px !important;
    max-height: 30px !important;
    line-height: 30px !important;
    white-space: nowrap !important;
    transition: all 0.18s ease !important;
    margin: 0 !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    box-shadow: none !important;
    border-radius: 999px !important;
}

html body .stApp div[data-testid="stBottom"] div[data-testid="stPopover"] > button:hover {
    background: rgba(255, 255, 255, 0.12) !important;
    color: #ffffff !important;
}

/* Hide built-in stChatInput file uploader button */
html body .stApp div[data-testid="stBottom"] [data-testid="stChatInput"] button[data-testid="stChatInputFileUploaderButton"] {
    display: none !important;
}

html body .stApp div[data-testid="stBottom"] [data-testid="stChatInput"] textarea {
    font-size: 0.9rem !important;
    color: #ffffff !important;
    padding: 0 0.2rem !important;
    margin: 0 !important;
    height: 30px !important;
    min-height: 30px !important;
    max-height: 30px !important;
    line-height: 30px !important;
    background: transparent !important;
    resize: none !important;
    border: none !important;
    outline: none !important;
}

/* Vibrant Pink Circular Action/Send Button — Positioned at absolute far right edge of the stHorizontalBlock capsule */
html body .stApp div[data-testid="stBottom"] button[data-testid="stChatInputSubmitButton"] {
    position: absolute !important;
    right: 8px !important;
    top: 50% !important;
    transform: translateY(-50%) !important;
    border-radius: 50% !important;
    background: linear-gradient(135deg, #ec4899, #f43f5e) !important;
    color: #ffffff !important;
    width: 32px !important;
    height: 32px !important;
    min-height: 32px !important;
    max-height: 32px !important;
    border: none !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    box-shadow: 0 2px 8px rgba(236, 72, 153, 0.4) !important;
    transition: transform 0.15s ease, opacity 0.15s ease !important;
    z-index: 999999 !important;
    padding: 0 !important;
}
html body .stApp div[data-testid="stBottom"] button[data-testid="stChatInputSubmitButton"]:hover {
    transform: translateY(-50%) scale(1.08) !important;
    opacity: 0.95 !important;
}
html body .stApp div[data-testid="stBottom"] button[data-testid="stChatInputSubmitButton"] svg {
    fill: #ffffff !important;
    color: #ffffff !important;
    width: 15px !important;
    height: 15px !important;
}
}

.small-note { color:#8a8d91; font-size:.76rem; text-align:center; margin-top:.5rem; }

/* typing indicator dots */
.typing-dots span { height:6px; width:6px; margin:0 2px; background:#c58af9; border-radius:50%; display:inline-block; animation: bounce 1.2s infinite ease-in-out; }
.typing-dots span:nth-child(2){ animation-delay:.15s; }
.typing-dots span:nth-child(3){ animation-delay:.3s; }
@keyframes bounce { 0%,80%,100%{ transform:scale(.6); opacity:.4;} 40%{ transform:scale(1); opacity:1;} }

img.chat-thumb { border-radius:12px; max-height:180px; margin:4px 6px 4px 0; }
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------------------

with st.sidebar:
    st.markdown(
        f'<div class="brand-row">{flower_logo_svg(34)}<div class="brand-name">{APP_NAME}</div></div>',
        unsafe_allow_html=True,
    )

    if st.button("＋  New chat", use_container_width=True):
        new_chat()
        st.rerun()

    st.text_input("Search chats", key="search_chats", placeholder="Search conversations", label_visibility="collapsed")
    query = st.session_state.search_chats.lower().strip()

    st.markdown("<div style='color:#9ca3af;font-size:.75rem;font-weight:600;letter-spacing:.5px;margin:1rem 0 .4rem;padding-left:.2rem;'>CHATS</div>", unsafe_allow_html=True)

    for chat_item in list(st.session_state.chats):
        if query and query not in chat_item["title"].lower():
            continue
        selected = chat_item["id"] == st.session_state.active_chat_id
        c1, c2 = st.columns([5.5, 1])
        with c1:
            icon = "💬 " if selected else "💬 "
            label = icon + chat_item["title"]
            if st.button(label, key=f"open_{chat_item['id']}", use_container_width=True):
                st.session_state.active_chat_id = chat_item["id"]
                st.rerun()
        with c2:
            with st.popover("⋮", use_container_width=True):
                st.caption("Chat Options")
                rename = st.text_input("Rename", value=chat_item["title"], key=f"rename_{chat_item['id']}")
                a, b = st.columns(2)
                if a.button("Save", key=f"save_{chat_item['id']}"):
                    chat_item["title"] = rename.strip() or "Untitled chat"
                    st.rerun()
                if b.button("Delete", key=f"delete_{chat_item['id']}"):
                    delete_chat(chat_item["id"])
                    st.rerun()

    st.divider()

    with st.popover("⚙️  Settings", use_container_width=True):
        st.caption("Assistant Personality")
        personality = st.selectbox("Assistant mode", list(PERSONALITIES), label_visibility="collapsed")
        if st.button("Apply mode", use_container_width=True):
            st.session_state.system_prompt = PERSONALITIES[personality]
            st.toast(f"Switched to {personality} mode")

        st.caption("Custom System Instructions")
        st.text_area("System prompt", key="system_prompt", height=120, label_visibility="collapsed")

        st.divider()
        st.caption("Chat History & Export")
        chat = active_chat()
        st.download_button(
            "⬇️  Download Markdown",
            export_current_chat(),
            file_name=f"{chat['title'].replace(' ', '_')}.md",
            mime="text/markdown",
            use_container_width=True,
        )
        if st.button("🗑️  Clear Current Chat", use_container_width=True):
            chat["messages"] = []
            chat["title"] = "New chat"
            st.rerun()

    st.markdown(
        "<div class='small-note'>Chats stored for active session.<br/>Settings scrollable list enabled.</div>",
        unsafe_allow_html=True,
    )

# --------------------------------------------------------------------------------------
# Main area
# --------------------------------------------------------------------------------------

chat = active_chat()

if not chat["messages"]:
    st.markdown(
        f'<div class="welcome">{flower_logo_svg(72)}<h1>Hello, <span class="grad">friend.</span></h1><p>What would you like to explore today?</p></div>',
        unsafe_allow_html=True,
    )

for i, msg in enumerate(chat["messages"]):
    avatar = "🧑" if msg["role"] == "user" else "🌸"
    with st.chat_message(msg["role"], avatar=avatar):
        if msg.get("images"):
            img_cols = st.columns(min(len(msg["images"]), 4) or 1)
            for j, uri in enumerate(msg["images"]):
                img_cols[j % len(img_cols)].image(uri, use_container_width=True)
        if msg.get("content"):
            st.markdown(fix_mermaid_syntax(msg["content"]))
        if msg["role"] == "assistant":
            c1, c2, c3 = st.columns([1, 1, 10])
            if c1.button("👍", key=f"up_{chat['id']}_{i}"):
                st.toast("Feedback recorded: Helpful!")
            if c2.button("👎", key=f"down_{chat['id']}_{i}"):
                st.toast("Feedback recorded: Needs improvement.")

# --------------------------------------------------------------------------------------
# Integrated Toolbar & Input Bar
# --------------------------------------------------------------------------------------

labels = visible_model_labels()
if st.session_state.model_label not in labels:
    st.session_state.model_label = labels[0]

with st.bottom:
    c_plus, c_input, c_pers, c_model, c_mic = st.columns([0.45, 2.2, 1.35, 1.65, 0.45])

    with c_plus:
        with st.popover("＋", help="Add attachments & camera"):
            st.caption("📷 Camera Photo")
            use_cam = st.checkbox("Open Camera", key="use_cam_toggle")
            if use_cam:
                cam_val = st.camera_input("Camera", label_visibility="collapsed", key="camera_shot_bar")
                if cam_val is not None:
                    if st.button("Attach Photo", key="use_camera_bar", use_container_width=True):
                        st.session_state.pending_images.append(image_to_data_uri(cam_val))
                        st.toast("Photo attached")

            st.divider()
            st.caption("📁 Upload Files")
            uploaded_files = st.file_uploader(
                "Upload files",
                type=["png", "jpg", "jpeg", "webp", "gif"],
                accept_multiple_files=True,
                key="bar_file_uploader",
                label_visibility="collapsed"
            )
            if uploaded_files:
                for uf in uploaded_files:
                    st.session_state.pending_images.append(image_to_data_uri(uf))
                st.toast(f"{len(uploaded_files)} file(s) attached")

    with c_input:
        chat_value = st.chat_input("Ask anything...")

    with c_pers:
        current_pers = st.session_state.get("personality_name", "Balanced")
        with st.popover(f"✨ {current_pers}"):
            st.caption("Assistant Personality")
            p_chosen = st.radio(
                "Mode",
                list(PERSONALITIES.keys()),
                index=list(PERSONALITIES.keys()).index(current_pers),
                label_visibility="collapsed"
            )
            if p_chosen != current_pers:
                st.session_state.personality_name = p_chosen
                st.session_state.system_prompt = PERSONALITIES[p_chosen]
                st.toast(f"Switched to {p_chosen} mode")
                st.rerun()

    with c_model:
        with st.popover(f"⚡ {st.session_state.model_label}"):
            st.caption(st.session_state.model_label)
            chosen = st.radio("Model", labels, index=labels.index(st.session_state.model_label), label_visibility="collapsed")
            st.session_state.model_label = chosen
            st.divider()
            st.caption("Creativity Level")
            st.slider("Creativity", 0.0, 1.5, step=0.1, key="temperature", label_visibility="collapsed")

    with c_mic:
        with st.popover("🎙️", help="Voice message"):
            st.caption("Voice Recording")
            audio_val = st.audio_input("Record voice", label_visibility="collapsed", key="voice_recorder_bar")
            if audio_val is not None:
                if st.button("Use Voice", key="use_voice_bar", use_container_width=True):
                    text = transcribe_audio(audio_val.getvalue())
                    if text:
                        st.session_state.pending_prompt = text
                        st.rerun()

prompt_text = None
prompt_images = []

pending = st.session_state.pop("pending_prompt", None)
if pending is not None:
    prompt_text = pending

if chat_value:
    typed_text = chat_value.text if hasattr(chat_value, "text") else chat_value
    typed_files = chat_value.files if hasattr(chat_value, "files") else []
    if typed_text:
        prompt_text = typed_text
    for f in typed_files:
        prompt_images.append(image_to_data_uri(f))

if st.session_state.pending_images:
    prompt_images.extend(st.session_state.pending_images)
    st.session_state.pending_images = []

if prompt_text or prompt_images:
    chat["messages"].append({"role": "user", "content": prompt_text or "", "images": prompt_images})
    if chat["title"] == "New chat":
        chat["title"] = make_title(prompt_text)

    with st.chat_message("user", avatar="🧑"):
        if prompt_images:
            img_cols = st.columns(min(len(prompt_images), 4) or 1)
            for j, uri in enumerate(prompt_images):
                img_cols[j % len(img_cols)].image(uri, use_container_width=True)
        if prompt_text:
            st.markdown(prompt_text)

    with st.chat_message("assistant", avatar="🌸"):
        selected_model_id = MODEL_CATALOG[st.session_state.model_label]
        has_images = any(m.get("images") for m in chat["messages"])

        if has_images and selected_model_id not in VISION_MODEL_IDS:
            selected_model_id = VISION_FALLBACK_ID

        candidate_ids = [selected_model_id] + [
            mid for mid in MODEL_CATALOG.values() if mid != selected_model_id
        ]
        if has_images:
            candidate_ids = [m for m in candidate_ids if m in VISION_MODEL_IDS] + \
                             [m for m in candidate_ids if m not in VISION_MODEL_IDS]

        success = False
        last_error = None

        placeholder = st.empty()
        placeholder.markdown('<div class="typing-dots"><span></span><span></span><span></span></div>', unsafe_allow_html=True)

        for model_candidate in candidate_ids:
            try:
                api_messages = build_api_messages(chat)

                stream = client.chat.completions.create(
                    model=model_candidate,
                    messages=api_messages,
                    temperature=st.session_state.temperature,
                    stream=True,
                )

                full_response = ""
                for chunk in stream:
                    if chunk.choices and chunk.choices[0].delta.content:
                        full_response += chunk.choices[0].delta.content
                        placeholder.markdown(fix_mermaid_syntax(full_response) + " ▌")

                answer_sanitized = fix_mermaid_syntax(full_response)
                placeholder.markdown(answer_sanitized)
                chat["messages"].append({"role": "assistant", "content": answer_sanitized})
                success = True
                break
            except Exception as e:
                last_error = e
                continue

        if not success:
            placeholder.empty()
            st.error(f"Pinky AI couldn't generate a response right now: {last_error}")
            if st.button("🔄 Retry request"):
                st.rerun()
