import io
import json
import os
import re
import tempfile
import unicodedata
import uuid
from datetime import datetime
from pathlib import Path
from fpdf import FPDF
import streamlit as st

from ingest import build_vectorstore, load_vectorstore
from rag_chain import (
    answer_policy_question,
    summarize_policy,
    analyze_policy_details,
    compare_policies,
    detect_risks_and_exclusions,
)

HISTORY_FILE = Path(__file__).resolve().parent / "chat_history.json"
META_FILE = Path(__file__).resolve().parent / "faiss_meta.json"


def _save_doc_meta(doc_name: str) -> None:
    META_FILE.write_text(json.dumps({"doc_name": doc_name}), encoding="utf-8")


def _load_doc_meta() -> str | None:
    if not META_FILE.exists():
        return None
    try:
        data = json.loads(META_FILE.read_text(encoding="utf-8"))
        name = data.get("doc_name")
        return str(name) if name else None
    except Exception:
        return None


def _load_saved_histories() -> list[dict]:
    if not HISTORY_FILE.exists():
        return []
    try:
        data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _persist_current_chat() -> None:
    if not st.session_state.get("messages"):
        return

    histories = _load_saved_histories()
    session_id = st.session_state.get("current_chat_id")
    if not session_id:
        session_id = str(uuid.uuid4())[:8]
        st.session_state.current_chat_id = session_id

    first_q = next(
        (m.get("content", "").strip() for m in st.session_state.messages if m.get("role") == "user"),
        "Policy Conversation",
    )
    title = (first_q[:45] + "...") if len(first_q) > 45 else first_q

    serialized_messages = []
    for msg in st.session_state.messages:
        clean_sources = []
        for src in msg.get("sources") or []:
            clean_sources.append({
                "source": src.get("source", "policy.pdf"),
                "page": src.get("page", "?"),
                "snippet": src.get("snippet", ""),
            })
        serialized_messages.append({
            "role": msg.get("role", "user"),
            "content": msg.get("content", ""),
            "sources": clean_sources,
        })

    record = {
        "id": session_id,
        "title": title,
        "doc_name": st.session_state.get("doc_name") or "Uploaded Policy",
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "messages": serialized_messages,
    }

    updated = [h for h in histories if h.get("id") != session_id]
    updated.insert(0, record)
    HISTORY_FILE.write_text(json.dumps(updated[:30], indent=2), encoding="utf-8")


def _delete_saved_history(session_id: str) -> None:
    histories = [h for h in _load_saved_histories() if h.get("id") != session_id]
    HISTORY_FILE.write_text(json.dumps(histories, indent=2), encoding="utf-8")
    if st.session_state.get("current_chat_id") == session_id:
        st.session_state.current_chat_id = None


def _clean_ui_markdown(text: str) -> str:
    return re.sub(r"\s*<br\s*/?>\s*", " · ", text, flags=re.IGNORECASE)


def _clean_pdf_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"\*\*|__|###+|##+|#", "", text)

    replacements = {
        "\u2014": "-",
        "\u2013": "-",
        "\u2011": "-",
        "\u2010": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "-",
        "\u00d7": "x",
        "\u2264": "<=",
        "\u2265": ">=",
        "\u20b9": "INR ",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)

    text = re.sub(r"[^\S\r\n]+", " ", text)
    lines = [ln.strip() for ln in text.splitlines()]
    cleaned = "\n".join(lines)
    return cleaned.encode("latin-1", errors="replace").decode("latin-1")


def _wrap_long_tokens(text: str, max_token_len: int = 38) -> str:
    parts: list[str] = []
    for token in text.split(" "):
        while len(token) > max_token_len:
            parts.append(token[:max_token_len])
            token = token[max_token_len:]
        parts.append(token)
    return " ".join(parts)


def _parse_markdown_blocks(text: str) -> list[tuple[str, object]]:
    blocks: list[tuple[str, object]] = []
    table_rows: list[list[str]] = []

    def flush_table() -> None:
        nonlocal table_rows
        if table_rows:
            col_count = max(len(r) for r in table_rows)
            normalized = [r + [""] * (col_count - len(r)) for r in table_rows]
            blocks.append(("table", normalized))
            table_rows = []

    for raw_line in _clean_pdf_text(text).splitlines():
        line = raw_line.strip()
        if not line:
            flush_table()
            blocks.append(("text", ""))
            continue

        if re.fullmatch(r"[\|\s:\-]+", line):
            continue

        if line.startswith("|") and line.endswith("|") and line.count("|") >= 2:
            cells = [_wrap_long_tokens(c.strip()) for c in line.strip("|").split("|")]
            table_rows.append(cells)
        else:
            flush_table()
            blocks.append(("text", _wrap_long_tokens(line)))

    flush_table()
    return blocks


def build_pdf_report(
    doc_name: str,
    summary: str | None,
    analysis: str | None,
    risks: str | None,
    messages: list[dict],
) -> bytes:
    pdf = FPDF()
    pdf.set_margins(14, 14, 14)
    pdf.set_auto_page_break(auto=True, margin=14)
    pdf.add_page()
    line_width = pdf.epw

    pdf.set_fill_color(67, 91, 79)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 15)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(
        line_width,
        10,
        _clean_pdf_text(f"  PolicyMate AI Report - {doc_name or 'Uploaded Policy'}"),
        fill=True,
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.set_text_color(30, 36, 33)
    pdf.ln(5)

    def write_section(heading: str, content: str) -> None:
        pdf.set_fill_color(234, 231, 225)
        pdf.set_text_color(67, 91, 79)
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(
            line_width,
            8,
            _clean_pdf_text(f"  {heading}"),
            fill=True,
            new_x="LMARGIN",
            new_y="NEXT",
        )
        pdf.set_text_color(30, 36, 33)
        pdf.ln(2)

        for block_type, payload in _parse_markdown_blocks(content):
            if block_type == "table":
                rows: list[list[str]] = payload  # type: ignore[assignment]
                pdf.set_font("Helvetica", "", 9)
                pdf.set_draw_color(205, 200, 191)
                pdf.set_x(pdf.l_margin)
                with pdf.table(
                    width=line_width,
                    text_align="LEFT",
                    line_height=5,
                    padding=2,
                ) as table:
                    for r_idx, row_data in enumerate(rows):
                        row = table.row()
                        if r_idx == 0:
                            pdf.set_font("Helvetica", "B", 9)
                            pdf.set_fill_color(244, 242, 238)
                        else:
                            pdf.set_font("Helvetica", "", 9)
                            pdf.set_fill_color(255, 255, 255)
                        for cell_val in row_data:
                            row.cell(cell_val)
                pdf.ln(3)
            else:
                line: str = payload  # type: ignore[assignment]
                pdf.set_font("Helvetica", "", 10)
                pdf.set_x(pdf.l_margin)
                if line == "":
                    pdf.ln(2.5)
                else:
                    pdf.multi_cell(
                        line_width,
                        5.2,
                        line,
                        new_x="LMARGIN",
                        new_y="NEXT",
                    )
        pdf.ln(4)

    write_section("Policy Summary", summary or "No policy summary generated yet.")
    write_section("Smart Policy Analysis", analysis or "No policy analysis generated yet.")
    write_section("Risk & Exclusion Detector", risks or "No risk & exclusion analysis generated yet.")

    if messages:
        qa_parts = []
        for idx, msg in enumerate(messages, start=1):
            label = f"Question {idx}:" if msg.get("role") == "user" else f"PolicyMate AI {idx}:"
            qa_parts.append(f"{label}\n{msg.get('content', '')}")
        qa_text = "\n\n".join(qa_parts)
    else:
        qa_text = "No questions asked yet."

    write_section("Q&A History", qa_text)

    out = pdf.output()
    if isinstance(out, (bytes, bytearray)):
        return bytes(out)
    buf = io.BytesIO()
    buf.write(out.encode("latin-1"))
    return buf.getvalue()


def _render_chat_workspace(muted_color: str) -> None:
    top_left, top_right = st.columns([2, 6])
    with top_left:
        if st.button("← Back to Dashboard", key="back_to_dashboard_btn", use_container_width=True):
            st.session_state.view_mode = "dashboard"
            st.rerun()
    with top_right:
        doc_label = st.session_state.doc_name or "No Policy Connected"
        st.markdown(
            f"<div style='padding-top:6px;color:{muted_color};font-size:14px;'>"
            f"<b>Dedicated Chat View</b> · Active Policy: <code>{doc_label}</code>"
            f"</div>",
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="section-heading">Ask PolicyMate AI</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Ask questions about coverage, waiting periods, "
        "exclusions, claims and policy conditions."
    )

    if st.session_state.get("chat_loaded_notice"):
        st.info(st.session_state.chat_loaded_notice)

    if st.session_state.vectorstore is None:
        st.info(
            "Please upload and index an insurance policy PDF in the sidebar first."
        )
        return

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    prompt = st.chat_input(
        "Ask PolicyMate about your insurance policy..."
    )

    if prompt:
        st.session_state.messages.append(
            {
                "role": "user",
                "content": prompt
            }
        )
        _persist_current_chat()

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner(
                "Analyzing your policy and preparing an answer..."
            ):
                try:
                    result = answer_policy_question(
                        st.session_state.vectorstore,
                        prompt
                    )

                    reply = result["answer"]
                    sources = result["sources"]

                    st.markdown(reply)

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": reply,
                            "sources": sources
                        }
                    )
                    _persist_current_chat()
                    st.rerun()

                except Exception as exc:
                    err_text = f"Error: {exc}"
                    st.error(err_text)
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": err_text
                        }
                    )
                    _persist_current_chat()


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="PolicyMate AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = load_vectorstore()

if "doc_name" not in st.session_state:
    st.session_state.doc_name = _load_doc_meta() or (
        "Uploaded Policy" if st.session_state.vectorstore else None
    )

if "messages" not in st.session_state:
    st.session_state.messages = []

if "current_chat_id" not in st.session_state:
    st.session_state.current_chat_id = str(uuid.uuid4())[:8]

if "chat_loaded_notice" not in st.session_state:
    st.session_state.chat_loaded_notice = None

if "view_mode" not in st.session_state:
    st.session_state.view_mode = "dashboard"

if "summary" not in st.session_state:
    st.session_state.summary = None

if "policy_analysis" not in st.session_state:
    st.session_state.policy_analysis = None

if "risk_analysis" not in st.session_state:
    st.session_state.risk_analysis = None

if "compare_vectorstore" not in st.session_state:
    st.session_state.compare_vectorstore = None

if "compare_doc_name" not in st.session_state:
    st.session_state.compare_doc_name = None

if "policy_comparison" not in st.session_state:
    st.session_state.policy_comparison = None

if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False


# --------------------------------------------------
# THEME COLORS (STONE & MUTED SAGE-SLATE + 3D DEPTH)
# --------------------------------------------------

if st.session_state.dark_mode:
    bg = "#131715"
    sidebar_bg = "#1A201D"
    card_bg = "#212824"
    text_color = "#F1F3F2"
    muted_color = "#A3B0A9"
    border_color = "#343F39"
    accent = "#7EA391"
    shadow_soft = "0 8px 20px -4px rgba(0, 0, 0, 0.45), 0 2px 6px -1px rgba(0, 0, 0, 0.3), inset 0 1px 0 rgba(255, 255, 255, 0.06)"
    shadow_hover = "0 14px 28px -6px rgba(0, 0, 0, 0.58), 0 4px 10px -2px rgba(126, 163, 145, 0.16), inset 0 1px 0 rgba(255, 255, 255, 0.1)"
    shadow_btn = "0 3px 0 #151A17, 0 8px 16px -4px rgba(0, 0, 0, 0.45)"
    shadow_primary = "0 4px 0 #2D3E35, 0 10px 20px -4px rgba(0, 0, 0, 0.48)"
    hero_shadow = "0 14px 28px -6px rgba(0, 0, 0, 0.55), inset 0 1px 0 rgba(255, 255, 255, 0.14)"
else:
    bg = "#EAE7E1"
    sidebar_bg = "#F7F5F2"
    card_bg = "#FFFFFF"
    text_color = "#1E2421"
    muted_color = "#5E6863"
    border_color = "#D8D3C8"
    accent = "#4F6B5D"
    shadow_soft = "0 8px 20px -4px rgba(30, 36, 33, 0.08), 0 2px 6px -1px rgba(30, 36, 33, 0.05), inset 0 1px 0 rgba(255, 255, 255, 0.95)"
    shadow_hover = "0 14px 26px -6px rgba(30, 36, 33, 0.14), 0 4px 10px -2px rgba(79, 107, 93, 0.14), inset 0 1px 0 rgba(255, 255, 255, 1)"
    shadow_btn = "0 3px 0 #CFC9BC, 0 6px 14px -4px rgba(30, 36, 33, 0.10)"
    shadow_primary = "0 4px 0 #374C41, 0 10px 18px -4px rgba(67, 91, 79, 0.28)"
    hero_shadow = "0 14px 28px -6px rgba(55, 76, 65, 0.25), inset 0 1px 0 rgba(255, 255, 255, 0.22)"


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown(
    f"""
    <style>
    .stApp {{
        background-color: {bg};
        color: {text_color};
    }}

    /* Sidebar base */
    [data-testid="stSidebar"] {{
        background-color: {sidebar_bg} !important;
        border-right: 1px solid {border_color};
        box-shadow: 4px 0 18px -6px rgba(30, 36, 33, 0.08);
    }}

    /* Sidebar headings, labels and normal text */
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] h4,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"],
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {{
        color: {text_color};
    }}

    [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
    [data-testid="stSidebar"] small {{
        color: {muted_color} !important;
    }}

    /* File uploader */
    [data-testid="stFileUploaderDropzone"] {{
        background-color: {card_bg} !important;
        border: 1.5px dashed {border_color} !important;
        border-radius: 14px !important;
        box-shadow: {shadow_soft};
        transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
    }}

    [data-testid="stFileUploaderDropzone"]:hover {{
        transform: translateY(-2px);
        box-shadow: {shadow_hover};
        border-color: {accent} !important;
    }}

    [data-testid="stFileUploaderDropzone"] *,
    [data-testid="stFileUploader"] small {{
        color: {text_color} !important;
    }}

    [data-testid="stFileUploaderDropzone"] button {{
        background-color: {card_bg} !important;
        color: {accent} !important;
        border: 1px solid {border_color} !important;
        box-shadow: {shadow_btn};
    }}

    /* Uploaded file chip & filename */
    [data-testid="stFileChip"] {{
        background-color: {card_bg} !important;
        color: {text_color} !important;
        border: 1px solid {border_color} !important;
        border-radius: 10px !important;
        box-shadow: {shadow_soft};
    }}

    [data-testid="stFileChip"] *,
    [data-testid="stFileChipName"] {{
        color: {text_color} !important;
    }}

    /* Uploaded file item chip inside file uploader */
    [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"],
    [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] > div,
    [data-testid="stFileUploader"] section + div,
    [data-testid="stFileUploader"] section + div > div,
    [data-testid="stFileUploader"] ul,
    [data-testid="stFileUploader"] li {{
        background-color: {card_bg} !important;
        color: {text_color} !important;
        border-color: {border_color} !important;
    }}

    [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] *,
    [data-testid="stFileUploader"] section + div *,
    [data-testid="stFileUploader"] ul *,
    [data-testid="stFileUploader"] li * {{
        color: {text_color} !important;
    }}

    /* Inline code pills */
    code {{
        background-color: {card_bg} !important;
        color: {text_color} !important;
        border: 1px solid {border_color} !important;
        border-radius: 7px;
        padding: 2px 7px;
        box-shadow: 0 2px 4px rgba(30, 36, 33, 0.06);
    }}

    /* Sidebar action buttons */
    [data-testid="stSidebar"] div.stButton > button {{
        width: 100%;
        min-height: 44px;
        border-radius: 12px;
        background-color: {card_bg} !important;
        color: {text_color} !important;
        border: 1px solid {border_color} !important;
        font-weight: 600;
        box-shadow: {shadow_btn};
        transition: transform 0.16s ease, box-shadow 0.16s ease, border-color 0.16s ease;
    }}

    [data-testid="stSidebar"] div.stButton > button:hover {{
        transform: translateY(-2px);
        border-color: {accent} !important;
        color: {accent} !important;
        box-shadow: {shadow_hover};
        background-color: {card_bg} !important;
    }}

    [data-testid="stSidebar"] div.stButton > button:active {{
        transform: translateY(1px);
    }}

    [data-testid="stSidebar"] div.stButton > button[kind="primary"] {{
        background: linear-gradient(180deg, #5B796A, #4B6658) !important;
        color: #FFFFFF !important;
        border: 1px solid #3D5448 !important;
        box-shadow: {shadow_primary};
    }}

    /* Status and information messages */
    [data-testid="stAlert"],
    [data-testid="stAlert"] > div,
    [data-testid="stAlert"] [data-baseweb="notification"],
    div[role="alert"] {{
        background-color: {card_bg} !important;
        border: 1px solid {border_color} !important;
        border-radius: 12px !important;
        box-shadow: {shadow_soft};
    }}

    [data-testid="stAlert"] *,
    div[role="alert"] *,
    [data-testid="stAlert"] p,
    [data-testid="stAlert"] span,
    [data-testid="stAlert"] [data-testid="stMarkdownContainer"] {{
        color: {text_color} !important;
    }}

    [data-testid="stAlert"] svg,
    div[role="alert"] svg {{
        fill: {accent} !important;
        color: {accent} !important;
    }}

    /* Checkbox box and label */
    [data-testid="stCheckbox"] label,
    [data-testid="stCheckbox"] p {{
        color: {text_color} !important;
    }}

    [data-testid="stCheckbox"] label > span:first-child,
    [data-testid="stCheckbox"] [data-baseweb="checkbox"] > div:first-child {{
        background-color: {card_bg} !important;
        border-color: {accent} !important;
        box-shadow: 0 2px 5px rgba(30, 36, 33, 0.12);
    }}

    /* Bottom chat input bar & box: match theme */
    [data-testid="stBottom"],
    [data-testid="stBottom"] > div,
    [data-testid="stBottomBlockContainer"] {{
        background-color: {bg} !important;
        background: {bg} !important;
        border-top: 1px solid {border_color} !important;
    }}

    [data-testid="stChatInput"],
    [data-testid="stChatInput"] > div,
    [data-testid="stChatInput"] [data-baseweb="textarea"],
    [data-testid="stChatInput"] textarea {{
        background-color: {card_bg} !important;
        color: {text_color} !important;
        border-color: {border_color} !important;
        caret-color: {accent} !important;
        box-shadow: {shadow_soft};
    }}

    [data-testid="stChatInput"] textarea::placeholder {{
        color: {muted_color} !important;
        opacity: 1 !important;
    }}

    [data-testid="stChatInput"] button,
    [data-testid="stChatInput"] button[data-testid="stChatInputSubmitButton"] {{
        background: linear-gradient(180deg, #5B796A, #4B6658) !important;
        color: #FFFFFF !important;
        border-radius: 10px !important;
    }}

    [data-testid="stHeader"] {{
        background-color: transparent;
    }}

    .block-container {{
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1450px;
    }}

    h1, h2, h3, h4, p, label {{
        color: {text_color};
    }}

    .main-title {{
        font-size: 32px;
        font-weight: 750;
        color: {text_color};
        letter-spacing: -1px;
    }}

    .subtitle {{
        color: {muted_color};
        font-size: 15px;
    }}

    /* 3D Hero Card */
    .hero {{
        background: linear-gradient(135deg, #435B4F 0%, #526B5E 55%, #627D6F 100%);
        padding: 30px;
        border-radius: 18px;
        border: 1px solid rgba(255, 255, 255, 0.20);
        color: white;
        margin-bottom: 22px;
        box-shadow: {hero_shadow};
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }}

    .hero:hover {{
        transform: translateY(-2px);
    }}

    .hero h2 {{
        color: white;
        font-size: 27px;
        margin-bottom: 8px;
        text-shadow: 0 2px 4px rgba(0, 0, 0, 0.18);
    }}

    .hero p {{
        color: #EDF2EF;
        font-size: 15px;
        margin-bottom: 0;
    }}

    /* 3D KPI Metric Cards */
    div[data-testid="stMetric"] {{
        background-color: {card_bg};
        border: 1px solid {border_color};
        border-bottom: 3px solid {accent};
        padding: 20px;
        border-radius: 16px;
        box-shadow: {shadow_soft};
        transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
    }}

    div[data-testid="stMetric"]:hover {{
        transform: translateY(-3px);
        box-shadow: {shadow_hover};
        border-color: {accent};
    }}

    div[data-testid="stMetric"] [data-testid="stMetricLabel"] {{
        color: {muted_color} !important;
        font-weight: 600;
    }}

    div[data-testid="stMetric"] [data-testid="stMetricValue"] {{
        color: {text_color} !important;
        font-weight: 800;
    }}

    /* 3D Buttons & Download Buttons */
    div.stButton > button,
    div.stDownloadButton > button,
    [data-testid="stBaseButton-secondary"] {{
        background-color: {card_bg} !important;
        color: {text_color} !important;
        border-radius: 12px;
        min-height: 44px;
        font-weight: 600;
        border: 1px solid {border_color} !important;
        box-shadow: {shadow_btn};
        transition: transform 0.16s ease, box-shadow 0.16s ease, border-color 0.16s ease;
    }}

    div.stButton > button[kind="primary"],
    [data-testid="stBaseButton-primary"] {{
        background: linear-gradient(180deg, #5B796A, #4B6658) !important;
        color: white !important;
        border: 1px solid #3D5448 !important;
        box-shadow: {shadow_primary};
    }}

    div.stButton > button:hover,
    div.stDownloadButton > button:hover,
    [data-testid="stBaseButton-secondary"]:hover {{
        transform: translateY(-2px);
        border-color: {accent} !important;
        color: {accent} !important;
        box-shadow: {shadow_hover};
        background-color: {card_bg} !important;
    }}

    div.stButton > button[kind="primary"]:hover,
    [data-testid="stBaseButton-primary"]:hover {{
        color: #FFFFFF !important;
        box-shadow: 0 14px 24px -5px rgba(67, 91, 79, 0.38);
    }}

    div.stButton > button:active,
    div.stDownloadButton > button:active {{
        transform: translateY(1px);
    }}

    /* 3D Chat Messages */
    div[data-testid="stChatMessage"] {{
        border: 1px solid {border_color};
        border-radius: 16px;
        padding: 14px;
        background-color: {card_bg};
        box-shadow: {shadow_soft};
    }}

    /* Chat answer text & Markdown tables contrast */
    div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"],
    div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p,
    div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li,
    div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] strong,
    div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] td,
    div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] th,
    div[data-testid="stChatMessage"] table,
    div[data-testid="stChatMessage"] tr,
    div[data-testid="stChatMessage"] th,
    div[data-testid="stChatMessage"] td {{
        color: {text_color} !important;
        border-color: {border_color} !important;
    }}

    /* 3D Expanders */
    div[data-testid="stExpander"] {{
        border: 1px solid {border_color};
        border-radius: 14px;
        background-color: {card_bg};
        box-shadow: {shadow_soft};
    }}

    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary *,
    [data-testid="stExpander"] svg,
    [data-baseweb="select"] svg,
    [data-testid="stFileUploader"] svg {{
        color: {text_color} !important;
        fill: {text_color} !important;
        opacity: 1 !important;
    }}

    [data-testid="stExpander"] summary:hover,
    [data-testid="stExpander"] summary:hover * {{
        color: {accent} !important;
        fill: {accent} !important;
    }}

    /* 3D Workspace Feature Cards */
    .feature-card {{
        background-color: {card_bg};
        border: 1px solid {border_color};
        border-bottom: 3px solid {border_color};
        border-radius: 16px;
        padding: 20px;
        min-height: 138px;
        margin-bottom: 14px;
        box-shadow: {shadow_soft};
        transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
    }}

    .feature-card:hover {{
        transform: translateY(-3px);
        box-shadow: {shadow_hover};
        border-color: {accent};
        border-bottom-color: {accent};
    }}

    .feature-card h4 {{
        font-size: 16px;
        margin: 8px 0;
        color: {text_color};
        font-weight: 700;
    }}

    .feature-card p {{
        font-size: 13px;
        color: {muted_color};
        margin: 0;
    }}

    .section-heading {{
        font-size: 21px;
        font-weight: 750;
        margin-top: 22px;
        margin-bottom: 14px;
        color: {text_color};
        text-shadow: 0 1px 2px rgba(30, 36, 33, 0.06);
    }}

    </style>
    """,
    unsafe_allow_html=True
)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown(
        """
        <div style="padding:10px 0 20px 0;">
            <div style="font-size:25px;font-weight:800;color:#4F6B5D;">
                🛡️ PolicyMate AI
            </div>
            <div style="font-size:12px;color:#5E6863;">
                YOUR INTELLIGENT POLICY ASSISTANT
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    st.subheader("Navigation")

    if st.button("🏠 Dashboard View", use_container_width=True):
        st.session_state.view_mode = "dashboard"
        st.rerun()

    if st.button("💬 Ask PolicyMate Chat", type="primary", use_container_width=True):
        st.session_state.view_mode = "chat"
        st.rerun()

    st.divider()

    st.subheader("Appearance")

    st.checkbox(
        "Dark Mode",
        key="dark_mode"
    )

    st.divider()

    st.subheader("Policy Workspace")

    uploaded_pdf = st.file_uploader(
        "Upload Insurance Policy",
        type=["pdf"],
        help="Upload your insurance policy PDF to analyze it."
    )

    if uploaded_pdf is not None:

        if st.button(
            "Process & Build Index",
            type="primary",
            use_container_width=True
        ):

            with st.spinner(
                "Processing PDF and building search index..."
            ):

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".pdf"
                ) as tmp:

                    tmp.write(uploaded_pdf.read())
                    tmp_path = tmp.name

                try:
                    vs = build_vectorstore(tmp_path)

                    st.session_state.vectorstore = vs
                    st.session_state.doc_name = uploaded_pdf.name
                    _save_doc_meta(uploaded_pdf.name)
                    st.session_state.messages = []
                    st.session_state.current_chat_id = str(uuid.uuid4())[:8]
                    st.session_state.chat_loaded_notice = None
                    st.session_state.summary = None
                    st.session_state.policy_analysis = None
                    st.session_state.risk_analysis = None
                    st.session_state.policy_comparison = None

                    st.success("Policy indexed successfully!")

                except Exception as exc:
                    st.error(f"Could not index PDF: {exc}")

                finally:
                    if os.path.exists(tmp_path):
                        try:
                            os.remove(tmp_path)
                        except OSError:
                            pass

    st.divider()

    if st.session_state.vectorstore is not None:

        st.success("Policy Connected")

        st.markdown("**Active Document**")

        st.caption(st.session_state.doc_name)

        if st.button(
            "Generate Policy Summary",
            use_container_width=True
        ):

            with st.spinner("Generating policy summary..."):

                try:
                    st.session_state.summary = summarize_policy(
                        st.session_state.vectorstore
                    )

                    st.success("Summary generated!")

                except Exception as exc:
                    st.error(f"Summary failed: {exc}")

        if st.button(
            "Clear Chat",
            use_container_width=True
        ):
            st.session_state.messages = []
            st.session_state.current_chat_id = str(uuid.uuid4())[:8]
            st.session_state.chat_loaded_notice = None
            st.rerun()

    else:
        st.info("Upload a policy PDF to get started.")

    st.divider()

    st.caption("Powered by Groq AI and FAISS")


# --------------------------------------------------
# DEDICATED CHAT VIEW vs. MAIN DASHBOARD
# --------------------------------------------------

if st.session_state.view_mode == "chat":
    _render_chat_workspace(muted_color)

else:

    # --------------------------------------------------
    # MAIN DASHBOARD HEADER
    # --------------------------------------------------

    st.markdown(
        """
        <div class="hero">
            <h2>Welcome to PolicyMate AI 👋</h2>
            <p>
                Understand your insurance policies with AI.
                Analyze coverage, discover exclusions and get
                answers from your policy documents.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    if st.button(
        "💬 Open Ask PolicyMate Chat",
        type="primary",
        key="dashboard_open_chat_btn",
        use_container_width=True,
    ):
        st.session_state.view_mode = "chat"
        st.rerun()

    st.markdown("")

    # --------------------------------------------------
    # DASHBOARD METRICS
    # --------------------------------------------------

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Active Policy",
            "1" if st.session_state.vectorstore else "0"
        )

    with col2:
        st.metric(
            "Questions Asked",
            sum(
                1 for msg in st.session_state.messages
                if msg["role"] == "user"
            )
        )

    with col3:
        st.metric(
            "AI Provider",
            "Groq AI"
        )

    # --------------------------------------------------
    # NAVIGATION TABS
    # --------------------------------------------------

    tab_overview, tab_analysis, tab_risk, tab_compare, tab_evidence, tab_summary = st.tabs(
        [
            "🏠 Overview",
            "🔍 Policy Analysis",
            "⚠️ Risk & Exclusions",
            "⚖️ Policy Comparison",
            "📑 Evidence Viewer",
            "📄 Policy Summary"
        ]
    )

    # --------------------------------------------------
    # OVERVIEW
    # --------------------------------------------------

    with tab_overview:

        st.markdown(
            '<div class="section-heading">Your Workspace</div>',
            unsafe_allow_html=True
        )

        col1, col2 = st.columns(2)

        with col1:
            st.markdown(
                """
                <div class="feature-card">
                    <div style="font-size:25px;">🔍</div>
                    <h4>Smart Policy Analysis</h4>
                    <p>
                        Understand benefits, coverage limits,
                        waiting periods and policy conditions.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col2:
            st.markdown(
                """
                <div class="feature-card">
                    <div style="font-size:25px;">⚖️</div>
                    <h4>Policy Comparison</h4>
                    <p>
                        Compare two insurance policies and
                        identify important differences.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

        col1, col2 = st.columns(2)

        with col1:
            st.markdown(
                """
                <div class="feature-card">
                    <div style="font-size:25px;">⚠️</div>
                    <h4>Risk & Exclusion Detector</h4>
                    <p>
                        Identify exclusions, limitations
                        and important conditions in the Risk & Exclusions tab.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col2:
            st.markdown(
                """
                <div class="feature-card">
                    <div style="font-size:25px;">📥</div>
                    <h4>Downloadable Reports</h4>
                    <p>
                        Generate and download a PDF
                        policy report.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

        col1, col2 = st.columns(2)

        with col1:
            st.markdown(
                """
                <div class="feature-card">
                    <div style="font-size:25px;">🕘</div>
                    <h4>Chat History</h4>
                    <p>
                        Saved conversations are persisted in <code>chat_history.json</code>
                        and can be loaded below.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col2:
            st.markdown(
                """
                <div class="feature-card">
                    <div style="font-size:25px;">📑</div>
                    <h4>Page-wise Evidence Viewer</h4>
                    <p>
                        Inspect cited policy pages and supporting excerpts in the
                        Evidence Viewer tab.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

        pdf_bytes = build_pdf_report(
            doc_name=st.session_state.doc_name or "Uploaded Policy",
            summary=st.session_state.summary,
            analysis=st.session_state.policy_analysis,
            risks=st.session_state.risk_analysis,
            messages=list(st.session_state.messages),
        )

        st.download_button(
            label="Download Report (.pdf)",
            data=pdf_bytes,
            file_name="policymate_report.pdf",
            mime="application/pdf",
            key="overview_download_report",
            use_container_width=True
        )

        st.markdown(
            '<div class="section-heading">Saved Chat History</div>',
            unsafe_allow_html=True
        )

        if st.session_state.get("chat_loaded_notice"):
            st.success(st.session_state.chat_loaded_notice)

        saved_chats = _load_saved_histories()
        if saved_chats:
            for item in saved_chats:
                c_title, c_load, c_del = st.columns([6, 1.5, 1.5])
                with c_title:
                    msg_count = len(item.get("messages", []))
                    is_active = item.get("id") == st.session_state.get("current_chat_id")
                    active_badge = " · **Active**" if is_active else ""
                    st.markdown(
                        f"**{item.get('title', 'Conversation')}**{active_badge}  \n"
                        f"<span style='color:{muted_color};font-size:13px;'>"
                        f"Policy: {item.get('doc_name', 'N/A')} · Updated: {item.get('updated_at', '')} · {msg_count} messages"
                        f"</span>",
                        unsafe_allow_html=True,
                    )
                with c_load:
                    if st.button("Load", key=f"load_chat_{item['id']}", use_container_width=True):
                        st.session_state.messages = list(item.get("messages", []))
                        st.session_state.current_chat_id = item["id"]
                        st.session_state.chat_loaded_notice = (
                            f"Loaded '{item.get('title', 'Conversation')}'."
                        )
                        st.session_state.view_mode = "chat"
                        st.rerun()
                with c_del:
                    if st.button("Delete", key=f"del_chat_{item['id']}", use_container_width=True):
                        _delete_saved_history(item["id"])
                        st.session_state.chat_loaded_notice = None
                        st.rerun()
        else:
            st.info("No saved chat sessions yet. Ask a question in Ask PolicyMate Chat to start saving history.")

    # --------------------------------------------------
    # POLICY ANALYSIS
    # --------------------------------------------------

    with tab_analysis:

        st.markdown(
            '<div class="section-heading">Smart Policy Analysis</div>',
            unsafe_allow_html=True
        )

        st.caption(
            "Structured breakdown of covered benefits, limits, waiting periods, and policy terms."
        )

        if st.session_state.vectorstore is None:
            st.info(
                "Upload and index a policy PDF in the sidebar first."
            )
        else:
            if st.button(
                "Run Policy Analysis",
                type="primary",
                key="tab_run_analysis",
                use_container_width=True
            ):
                with st.spinner("Analyzing coverage, limits, and conditions..."):
                    try:
                        st.session_state.policy_analysis = analyze_policy_details(
                            st.session_state.vectorstore
                        )
                    except Exception as exc:
                        st.error(f"Analysis failed: {exc}")

            if st.session_state.policy_analysis:
                st.markdown(_clean_ui_markdown(st.session_state.policy_analysis))
            else:
                st.info(
                    "Click Run Policy Analysis above to generate a structured analysis."
                )

    # --------------------------------------------------
    # RISK & EXCLUSIONS
    # --------------------------------------------------

    with tab_risk:

        st.markdown(
            '<div class="section-heading">Risk & Exclusion Detector</div>',
            unsafe_allow_html=True
        )

        st.caption(
            "Identify exclusions, waiting periods, limits, and potential claim risks."
        )

        if st.session_state.vectorstore is None:
            st.info(
                "Upload and index a policy PDF in the sidebar first."
            )
        else:
            if st.button(
                "Detect Risks & Exclusions",
                type="primary",
                key="tab_run_risk_detector",
                use_container_width=True
            ):
                with st.spinner("Scanning policy for exclusions, waiting periods, and risks..."):
                    try:
                        st.session_state.risk_analysis = detect_risks_and_exclusions(
                            st.session_state.vectorstore
                        )
                    except Exception as exc:
                        st.error(f"Risk detection failed: {exc}")

            if st.session_state.risk_analysis:
                st.markdown(_clean_ui_markdown(st.session_state.risk_analysis))
            else:
                st.info(
                    "Click Detect Risks & Exclusions above to scan your policy."
                )

    # --------------------------------------------------
    # POLICY COMPARISON
    # --------------------------------------------------

    with tab_compare:

        st.markdown(
            '<div class="section-heading">Policy Comparison</div>',
            unsafe_allow_html=True
        )

        st.caption(
            "Upload a second policy PDF to compare coverage, limits, waiting periods, and exclusions side by side."
        )

        if st.session_state.vectorstore is None:
            st.info(
                "Upload and index your primary policy PDF in the sidebar first."
            )
        else:
            st.markdown(f"**Policy A (Active):** {st.session_state.doc_name}")

            compare_pdf = st.file_uploader(
                "Upload Second Policy to Compare (Policy B)",
                type=["pdf"],
                key="compare_policy_uploader",
                help="Upload a second insurance policy PDF to compare against your active policy."
            )

            if compare_pdf is not None:
                if st.button(
                    "Index Second Policy & Compare",
                    type="primary",
                    key="run_policy_comparison_btn",
                    use_container_width=True
                ):
                    with tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=".pdf"
                    ) as tmp_cmp:
                        tmp_cmp.write(compare_pdf.getbuffer())
                        tmp_cmp_path = tmp_cmp.name

                    try:
                        with st.spinner("Indexing second policy PDF..."):
                            cmp_vs = build_vectorstore(tmp_cmp_path, index_dir="faiss_index_compare")
                            st.session_state.compare_vectorstore = cmp_vs
                            st.session_state.compare_doc_name = compare_pdf.name

                        with st.spinner("Generating side-by-side policy comparison with Groq AI..."):
                            comp_result = compare_policies(
                                primary_vectorstore=st.session_state.vectorstore,
                                primary_name=st.session_state.doc_name or "Policy A",
                                secondary_vectorstore=cmp_vs,
                                secondary_name=compare_pdf.name,
                            )

                        if comp_result and comp_result.strip():
                            st.session_state.policy_comparison = comp_result.strip()
                        else:
                            st.warning(
                                "Comparison returned an empty response. Please click 'Index Second Policy & Compare' again."
                            )
                    except Exception as exc:
                        st.error(f"Comparison failed: {exc}")
                    finally:
                        if os.path.exists(tmp_cmp_path):
                            try:
                                os.remove(tmp_cmp_path)
                            except OSError:
                                pass

            if st.session_state.policy_comparison:
                st.markdown(
                    f"**Comparing:** `{st.session_state.doc_name}` vs. `{st.session_state.compare_doc_name}`"
                )
                st.markdown(_clean_ui_markdown(st.session_state.policy_comparison))
            elif compare_pdf is None:
                st.info("Upload Policy B above and click **Index Second Policy & Compare**.")

    # --------------------------------------------------
    # PAGE-WISE EVIDENCE VIEWER
    # --------------------------------------------------

    with tab_evidence:

        st.markdown(
            '<div class="section-heading">Page-wise Evidence Viewer</div>',
            unsafe_allow_html=True
        )

        st.caption(
            "Review the exact policy pages and extracted passages retrieved for questions in this session."
        )

        qa_entries = [
            (idx + 1, st.session_state.messages[idx], st.session_state.messages[idx + 1])
            for idx in range(0, len(st.session_state.messages) - 1, 2)
            if st.session_state.messages[idx].get("role") == "user"
            and st.session_state.messages[idx + 1].get("role") == "assistant"
        ]

        if not qa_entries:
            st.info("No Q&A evidence available yet. Ask a question in Ask PolicyMate Chat to view page-wise sources.")
        else:
            for q_num, q_msg, a_msg in qa_entries:
                sources = a_msg.get("sources") or []
                st.markdown(f"#### Q{q_num}: {q_msg.get('content', '')}")
                if not sources:
                    st.caption("No source excerpts recorded for this response.")
                else:
                    by_page: dict[str, list[dict]] = {}
                    for src in sources:
                        p_raw = src.get("page", "?")
                        p_label = f"Page {int(p_raw) + 1}" if isinstance(p_raw, int) else f"Page {p_raw}"
                        by_page.setdefault(p_label, []).append(src)

                    for p_label, items in by_page.items():
                        with st.expander(f"{p_label} ({len(items)} excerpt{'s' if len(items) > 1 else ''})", expanded=True):
                            for item in items:
                                st.caption(f"Source: {item.get('source', 'policy.pdf')}")
                                st.write(item.get("snippet", ""))
                st.divider()

    # --------------------------------------------------
    # POLICY SUMMARY
    # --------------------------------------------------

    with tab_summary:

        st.markdown(
            '<div class="section-heading">Policy Summary</div>',
            unsafe_allow_html=True
        )

        st.caption(
            "Your AI-generated overview of the uploaded insurance policy."
        )

        if st.session_state.summary:

            st.markdown(st.session_state.summary)

        else:

            st.info(
                "No summary generated yet. Click Generate Policy Summary "
                "in the sidebar to create one."
            )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    """
    <div style="text-align:center;padding:12px;color:#5E6863;">
        🛡️ PolicyMate AI · Intelligent Insurance Policy Assistant
    </div>
    """,
    unsafe_allow_html=True
)