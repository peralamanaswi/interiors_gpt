"""
DecorGenie – AI Interior Design Assistant
Streamlit app powered by Groq API for personalized room design recommendations.

Uses direct LLM prompting (Groq chat completions) — no RAG, vector stores, or retrieval.
"""

from __future__ import annotations

import io
import os
import re
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import streamlit as st
from dotenv import load_dotenv
from groq import Groq

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
EXPORTS_DIR = BASE_DIR / "exports" / "generated_reports"
DB_PATH = BASE_DIR / "exports" / "design_history.db"

DEFAULT_MODEL = "llama-3.3-70b-versatile"
MAX_TOKENS = 4096
TEMPERATURE = 0.7

ROOM_TYPES = [
    "Living Room",
    "Bedroom",
    "Kitchen",
    "Home Office",
    "Dining Room",
    "Study Room",
]

DESIGN_STYLES = [
    "Minimalist",
    "Scandinavian",
    "Bohemian",
    "Modern",
    "Industrial",
    "Traditional",
    "Contemporary",
]

SPECIAL_REQUIREMENT_OPTIONS = [
    "Child-friendly",
    "Pet-friendly",
    "Storage-focused",
    "Rental-friendly",
    "Luxury look on a small budget",
    "None",
]

SYSTEM_PROMPT = """You are a professional interior designer with expertise in:
- Space planning
- Furniture arrangement
- Color theory
- Lighting design
- Budget-friendly home decoration
- Indian home interiors

Provide realistic and practical recommendations based on the user's room dimensions, style preferences, and budget."""

PROMPT_TEMPLATE = """Act as an expert interior designer.

Design a {room_type} with dimensions {dimensions} in {style} style.
The budget is ₹{budget}.
Existing furniture: {existing_furniture}
Preferred colors: {preferred_colors}
Special requirements: {special_requirements}

Return the response using the following Markdown structure:

# Room Overview
# Furniture Placement
# Recommended Color Palette
# Lighting Suggestions
# Decor Ideas
# Budget Allocation
# Step-by-Step Makeover Plan
# Maintenance Tips
# Future Upgrade Ideas

Ensure recommendations are:
- Practical
- Budget-conscious
- Suitable for homes in India
- Organized and easy to understand

At the end, add a section titled "# Shopping Checklist" with a bulleted list of items to buy with approximate prices in Indian Rupees."""


# ---------------------------------------------------------------------------
# Environment & Groq client
# ---------------------------------------------------------------------------


def load_environment() -> str:
    """Load Groq API key from Streamlit secrets or .env file."""
    try:
        if hasattr(st, "secrets") and st.secrets.get("GROQ_API_KEY"):
            return str(st.secrets["GROQ_API_KEY"]).strip()
    except (FileNotFoundError, KeyError, AttributeError):
        pass
    load_dotenv(BASE_DIR / ".env")
    return os.getenv("GROQ_API_KEY", "").strip()


def get_groq_client(api_key: str) -> Groq:
    """Initialize and return the Groq client."""
    return Groq(api_key=api_key)


# ---------------------------------------------------------------------------
# Validation & prompt building
# ---------------------------------------------------------------------------


def validate_inputs(
    room_type: str,
    dimensions: str,
    style: str,
    budget: float,
    existing_furniture: str,
    preferred_colors: str,
) -> tuple[bool, str]:
    """Validate user form inputs before calling the API."""
    if not room_type:
        return False, "Please select a room type."
    if not dimensions or not dimensions.strip():
        return False, "Please enter room dimensions (e.g., 12 x 14 ft)."
    if not re.search(r"\d", dimensions):
        return False, "Dimensions should include numeric values (e.g., 12 x 14 ft)."
    if not style:
        return False, "Please select a design style."
    if budget <= 0:
        return False, "Budget must be greater than ₹0."
    if budget > 50_000_000:
        return False, "Please enter a realistic budget amount."
    if not existing_furniture.strip():
        return False, "Please describe existing furniture (or write 'None')."
    if not preferred_colors.strip():
        return False, "Please enter preferred colors (or write 'Open to suggestions')."
    return True, ""


def build_user_prompt(
    room_type: str,
    dimensions: str,
    style: str,
    budget: float,
    existing_furniture: str,
    preferred_colors: str,
    special_requirements: str,
) -> str:
    """Fill the prompt template with user inputs."""
    return PROMPT_TEMPLATE.format(
        room_type=room_type,
        dimensions=dimensions.strip(),
        style=style,
        budget=f"{budget:,.0f}",
        existing_furniture=existing_furniture.strip(),
        preferred_colors=preferred_colors.strip(),
        special_requirements=special_requirements.strip() or "None",
    )


# ---------------------------------------------------------------------------
# Groq API
# ---------------------------------------------------------------------------


def generate_design(
    client: Groq,
    user_prompt: str,
    model: str = DEFAULT_MODEL,
) -> str:
    """Send the design request to Groq and return the assistant message."""
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
    )
    content = response.choices[0].message.content
    if not content:
        raise ValueError("The model returned an empty response.")
    return content.strip()


def generate_style_comparison(
    client: Groq,
    room_type: str,
    dimensions: str,
    styles: list[str],
    budget: float,
    model: str = DEFAULT_MODEL,
) -> str:
    """Generate a brief comparison across multiple design styles."""
    prompt = (
        f"Compare these interior design styles for a {room_type} "
        f"({dimensions}) with a budget of ₹{budget:,.0f} for an Indian home: "
        f"{', '.join(styles)}.\n\n"
        "For each style, provide 3–4 bullet points covering mood, furniture, "
        "colors, and budget fit. End with a recommendation table in Markdown."
    )
    return generate_design(client, prompt, model=model)


# ---------------------------------------------------------------------------
# SQLite design history
# ---------------------------------------------------------------------------


def init_database() -> None:
    """Create the design history table if it does not exist."""
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS designs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                room_type TEXT NOT NULL,
                style TEXT NOT NULL,
                budget REAL NOT NULL,
                dimensions TEXT NOT NULL,
                report TEXT NOT NULL
            )
            """
        )


def save_design_history(
    room_type: str,
    style: str,
    budget: float,
    dimensions: str,
    report: str,
) -> int:
    """Persist a generated design report and return the row id."""
    init_database()
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.execute(
            """
            INSERT INTO designs (created_at, room_type, style, budget, dimensions, report)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (created_at, room_type, style, budget, dimensions, report),
        )
        return int(cursor.lastrowid)


def fetch_design_history(limit: int = 10) -> list[dict[str, Any]]:
    """Return recent design records."""
    init_database()
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT id, created_at, room_type, style, budget, dimensions
            FROM designs
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def fetch_design_by_id(design_id: int) -> Optional[str]:
    """Load a saved report by id."""
    init_database()
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute(
            "SELECT report FROM designs WHERE id = ?", (design_id,)
        ).fetchone()
    return row[0] if row else None


# ---------------------------------------------------------------------------
# Export helpers
# ---------------------------------------------------------------------------


def save_report_to_disk(content: str, room_type: str, style: str, ext: str) -> Path:
    """Save report content to exports/generated_reports."""
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_room = re.sub(r"[^\w\-]", "_", room_type.lower())
    safe_style = re.sub(r"[^\w\-]", "_", style.lower())
    filename = f"decorgenie_{safe_room}_{safe_style}_{timestamp}.{ext}"
    path = EXPORTS_DIR / filename
    path.write_text(content, encoding="utf-8")
    return path


def export_pdf(report: str, metadata: dict[str, str]) -> bytes:
    """Export the design report as a PDF using reportlab."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, topMargin=0.75 * inch, bottomMargin=0.75 * inch)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "CustomTitle",
        parent=styles["Heading1"],
        fontSize=18,
        spaceAfter=12,
    )
    body_style = ParagraphStyle(
        "CustomBody",
        parent=styles["Normal"],
        fontSize=10,
        leading=14,
        spaceAfter=6,
    )

    story = [
        Paragraph("DecorGenie – AI Interior Design Report", title_style),
        Spacer(1, 12),
    ]
    meta_lines = " | ".join(f"<b>{k}:</b> {v}" for k, v in metadata.items())
    story.append(Paragraph(meta_lines, body_style))
    story.append(Spacer(1, 16))

    for line in report.split("\n"):
        text = line.strip()
        if not text:
            story.append(Spacer(1, 6))
            continue
        if text.startswith("# "):
            story.append(Paragraph(text[2:], styles["Heading2"]))
        elif text.startswith("## "):
            story.append(Paragraph(text[3:], styles["Heading3"]))
        elif text.startswith("- ") or text.startswith("* "):
            story.append(Paragraph(f"• {text[2:]}", body_style))
        else:
            safe = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            story.append(Paragraph(safe, body_style))

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


def export_docx(report: str, metadata: dict[str, str]) -> bytes:
    """Export the design report as a Word document."""
    from docx import Document
    from docx.shared import Pt

    document = Document()
    document.add_heading("DecorGenie – AI Interior Design Report", 0)
    for key, value in metadata.items():
        document.add_paragraph(f"{key}: {value}")

    for line in report.split("\n"):
        text = line.strip()
        if not text:
            continue
        if text.startswith("# "):
            document.add_heading(text[2:], level=1)
        elif text.startswith("## "):
            document.add_heading(text[3:], level=2)
        elif text.startswith("- ") or text.startswith("* "):
            document.add_paragraph(text[2:], style="List Bullet")
        else:
            p = document.add_paragraph(text)
            p.style.font.size = Pt(11)

    buffer = io.BytesIO()
    document.save(buffer)
    buffer.seek(0)
    return buffer.getvalue()


def estimate_furniture_costs(room_type: str, budget: float) -> dict[str, float]:
    """
    Rough Indian furniture cost estimator by category (% of total budget).
    For educational use – actual prices vary by city and brand.
    """
    allocations: dict[str, dict[str, float]] = {
        "Living Room": {"Sofa": 0.35, "Coffee table": 0.10, "TV unit": 0.15, "Rug & decor": 0.15, "Lighting": 0.10, "Misc": 0.15},
        "Bedroom": {"Bed & mattress": 0.40, "Wardrobe": 0.25, "Side tables": 0.08, "Lighting": 0.07, "Decor": 0.10, "Misc": 0.10},
        "Kitchen": {"Modular units": 0.45, "Appliances": 0.25, "Storage": 0.12, "Lighting": 0.08, "Misc": 0.10},
        "Home Office": {"Desk & chair": 0.35, "Shelving": 0.20, "Lighting": 0.12, "Storage": 0.18, "Decor": 0.15},
        "Dining Room": {"Dining set": 0.40, "Sideboard": 0.20, "Lighting": 0.12, "Rug & decor": 0.18, "Misc": 0.10},
        "Study Room": {"Desk & chair": 0.30, "Bookshelves": 0.25, "Lighting": 0.12, "Storage": 0.18, "Misc": 0.15},
    }
    shares = allocations.get(room_type, allocations["Living Room"])
    return {category: round(budget * share, 0) for category, share in shares.items()}


# ---------------------------------------------------------------------------
# UI styling
# ---------------------------------------------------------------------------


def inject_custom_css(theme: str = "light") -> None:
    """Inject custom CSS for a modern, responsive layout."""
    if theme == "dark":
        bg = "#0f1419"
        card = "#1a2332"
        text = "#e8eef4"
        accent = "#7dd3fc"
        border = "#2d3a4f"
    else:
        bg = "#f8fafc"
        card = "#ffffff"
        text = "#1e293b"
        accent = "#0ea5e9"
        border = "#e2e8f0"

    st.markdown(
        f"""
        <style>
        .stApp {{
            background: linear-gradient(135deg, {bg} 0%, {card} 100%);
        }}
        .main-header {{
            font-size: 2.4rem;
            font-weight: 700;
            color: {text};
            margin-bottom: 0.25rem;
        }}
        .sub-header {{
            font-size: 1.1rem;
            color: {accent};
            margin-bottom: 1.5rem;
        }}
        .feature-card {{
            background: {card};
            border: 1px solid {border};
            border-radius: 12px;
            padding: 1rem 1.25rem;
            margin-bottom: 0.75rem;
            box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        }}
        .sidebar-section {{
            font-weight: 600;
            color: {accent};
            margin-top: 1rem;
        }}
        div[data-testid="stForm"] {{
            background: {card};
            border: 1px solid {border};
            border-radius: 12px;
            padding: 1.5rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> tuple[str, str]:
    """Render sidebar content and return (theme, model)."""
    with st.sidebar:
        st.image("https://img.icons8.com/fluency/96/home.png", width=72)
        st.markdown("### DecorGenie")
        st.caption("AI Interior Design Assistant")

        st.markdown('<p class="sidebar-section">Project Overview</p>', unsafe_allow_html=True)
        st.markdown(
            "DecorGenie helps you plan beautiful, practical room makeovers "
            "tailored for Indian homes—using AI-powered design recommendations."
        )

        st.markdown('<p class="sidebar-section">Features</p>', unsafe_allow_html=True)
        features = [
            "Furniture placement suggestions",
            "Color palette recommendations",
            "Lighting & decor ideas",
            "Budget allocation (₹)",
            "Step-by-step makeover plan",
            "Export MD, TXT, PDF, DOCX",
            "Design history (SQLite)",
            "Style comparison mode",
        ]
        for feat in features:
            st.markdown(f"- {feat}")

        st.markdown('<p class="sidebar-section">Example Use Cases</p>', unsafe_allow_html=True)
        st.markdown(
            "- Redesign a rental bedroom on ₹50,000\n"
            "- Plan a child-friendly living room\n"
            "- Upgrade a home office for WFH\n"
            "- Scandinavian makeover for a small flat"
        )

        st.markdown('<p class="sidebar-section">Tips for Best Results</p>', unsafe_allow_html=True)
        st.markdown(
            "- Enter accurate room dimensions\n"
            "- List existing furniture honestly\n"
            "- Mention rental or pet constraints\n"
            "- Set a realistic budget in ₹"
        )

        st.divider()
        theme = st.selectbox("Theme", ["Light", "Dark"], key="ui_theme")
        model = st.text_input("Groq model", value=DEFAULT_MODEL, help="Configurable model name")

        if not load_environment():
            st.warning("Set GROQ_API_KEY in `.env` to enable generation.")

    return theme.lower(), model.strip() or DEFAULT_MODEL


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(
        page_title="DecorGenie – AI Interior Design Assistant",
        page_icon="🏠",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    theme, model = render_sidebar()
    inject_custom_css(theme)

    col_title, col_badge = st.columns([4, 1])
    with col_title:
        st.markdown('<p class="main-header">DecorGenie – AI Interior Design Assistant</p>', unsafe_allow_html=True)
        st.markdown(
            '<p class="sub-header">Transform your space with AI-powered interior design guidance</p>',
            unsafe_allow_html=True,
        )
    with col_badge:
        st.markdown("🇮🇳 **Made for Indian homes**")

    tab_design, tab_compare, tab_history = st.tabs(
        ["✨ Generate Design", "🔀 Compare Styles", "📚 Design History"]
    )

    # Session state defaults
    if "generated_report" not in st.session_state:
        st.session_state.generated_report = None
    if "report_metadata" not in st.session_state:
        st.session_state.report_metadata = {}

    with tab_design:
        render_design_form(theme, model)

    with tab_compare:
        render_compare_tab(model)

    with tab_history:
        render_history_tab()


def render_design_form(theme: str, model: str) -> None:
    """Main design input form and results."""
    api_key = load_environment()

    with st.form("design_form", clear_on_submit=False):
        st.subheader("Room Details")
        c1, c2, c3 = st.columns(3)
        with c1:
            room_type = st.selectbox("Room Type", ROOM_TYPES)
        with c2:
            dimensions = st.text_input("Room Dimensions", placeholder="e.g., 12 x 14 ft")
        with c3:
            style = st.selectbox("Design Style", DESIGN_STYLES)

        st.subheader("Preferences & Budget")
        c4, c5 = st.columns(2)
        with c4:
            budget = st.number_input(
                "Budget (Indian Rupees ₹)",
                min_value=1000,
                max_value=50_000_000,
                value=75000,
                step=5000,
                format="%d",
            )
        with c5:
            special_selected = st.multiselect(
                "Special Requirements",
                [opt for opt in SPECIAL_REQUIREMENT_OPTIONS if opt != "None"],
                default=[],
            )
            special_custom = st.text_input(
                "Other requirements (optional)",
                placeholder="e.g., Vastu-friendly, low maintenance",
            )

        special_requirements = ", ".join(special_selected)
        if special_custom.strip():
            special_requirements = (
                f"{special_requirements}, {special_custom}".strip(", ")
                if special_requirements
                else special_custom.strip()
            )

        existing_furniture = st.text_area(
            "Existing Furniture",
            placeholder="e.g., 3-seater sofa, TV unit, floor lamp — or write 'None'",
            height=80,
        )
        preferred_colors = st.text_input(
            "Preferred Colors",
            placeholder="e.g., beige, sage green, warm white — or 'Open to suggestions'",
        )

        st.subheader("Cost Estimator (approx.)")
        estimates = estimate_furniture_costs(room_type, float(budget))
        est_cols = st.columns(len(estimates))
        for col, (cat, amount) in zip(est_cols, estimates.items()):
            col.metric(cat, f"₹{amount:,.0f}")

        btn_col1, btn_col2, _ = st.columns([1, 1, 2])
        generate_btn = btn_col1.form_submit_button("✨ Generate Design", type="primary", width="stretch")
        clear_btn = btn_col2.form_submit_button("🗑️ Clear Inputs", width="stretch")

    if clear_btn:
        st.session_state.generated_report = None
        st.session_state.report_metadata = {}
        st.success("Inputs cleared. Fill the form again to generate a new design.")
        st.rerun()

    if generate_btn:
        if not api_key:
            st.error(
                "GROQ_API_KEY not found. Copy `.env.example` to `.env` and add your key from "
                "https://console.groq.com"
            )
            return

        valid, message = validate_inputs(
            room_type, dimensions, style, float(budget),
            existing_furniture, preferred_colors,
        )
        if not valid:
            st.error(message)
            return

        user_prompt = build_user_prompt(
            room_type, dimensions, style, float(budget),
            existing_furniture, preferred_colors, special_requirements,
        )

        try:
            client = get_groq_client(api_key)
            with st.spinner("DecorGenie is crafting your personalized design plan…"):
                report = generate_design(client, user_prompt, model=model)

            st.session_state.generated_report = report
            st.session_state.report_metadata = {
                "Room": room_type,
                "Dimensions": dimensions,
                "Style": style,
                "Budget": f"₹{budget:,.0f}",
                "Generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
            }

            design_id = save_design_history(
                room_type, style, float(budget), dimensions, report
            )
            md_path = save_report_to_disk(report, room_type, style, "md")
            save_report_to_disk(report, room_type, style, "txt")

            st.success(f"Design generated successfully! Saved to history (#{design_id}).")
            st.caption(f"Report saved: `{md_path.name}`")

        except Exception as exc:
            st.error(f"Could not generate design: {exc}")
            return

    if st.session_state.generated_report:
        render_report_output(st.session_state.generated_report, st.session_state.report_metadata)


def render_report_output(report: str, metadata: dict[str, str]) -> None:
    """Display report and download options."""
    st.divider()
    st.subheader("Your Personalized Design Plan")
    meta_str = " · ".join(f"**{k}:** {v}" for k, v in metadata.items())
    st.markdown(meta_str)

    with st.expander("📋 Quick summary (copy for notes)"):
        first_section = report[:800] + ("…" if len(report) > 800 else "")
        st.text_area("Excerpt", value=first_section, height=120, label_visibility="collapsed")

    st.markdown(report)

    filename_base = f"decorgenie_{metadata.get('Room', 'room')}_{datetime.now().strftime('%Y%m%d')}"
    filename_base = re.sub(r"[^\w\-]", "_", filename_base.lower())

    d1, d2, d3, d4 = st.columns(4)
    with d1:
        st.download_button(
            "⬇️ Download Markdown",
            data=report,
            file_name=f"{filename_base}.md",
            mime="text/markdown",
            width="stretch",
        )
    with d2:
        st.download_button(
            "⬇️ Download Text",
            data=report,
            file_name=f"{filename_base}.txt",
            mime="text/plain",
            width="stretch",
        )
    with d3:
        try:
            pdf_bytes = export_pdf(report, metadata)
            st.download_button(
                "⬇️ Download PDF",
                data=pdf_bytes,
                file_name=f"{filename_base}.pdf",
                mime="application/pdf",
                width="stretch",
            )
        except Exception as exc:
            st.caption(f"PDF export unavailable: {exc}")

    with d4:
        try:
            docx_bytes = export_docx(report, metadata)
            st.download_button(
                "⬇️ Download DOCX",
                data=docx_bytes,
                file_name=f"{filename_base}.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                width="stretch",
            )
        except Exception as exc:
            st.caption(f"DOCX export unavailable: {exc}")


def render_compare_tab(model: str) -> None:
    """Compare multiple design styles for the same room."""
    api_key = load_environment()
    st.markdown("Compare how different styles would suit the same room.")

    c1, c2 = st.columns(2)
    with c1:
        room_type = st.selectbox("Room Type ", ROOM_TYPES, key="cmp_room")
        dimensions = st.text_input("Dimensions ", placeholder="12 x 14 ft", key="cmp_dim")
    with c2:
        budget = st.number_input("Budget (₹) ", min_value=1000, value=75000, step=5000, key="cmp_budget")
        styles = st.multiselect("Styles to compare", DESIGN_STYLES, default=["Modern", "Scandinavian"])

    if st.button("Compare Styles", type="primary"):
        if not api_key:
            st.error("Set GROQ_API_KEY in `.env` first.")
            return
        if len(styles) < 2:
            st.warning("Select at least two styles to compare.")
            return
        if not dimensions.strip():
            st.error("Enter room dimensions.")
            return
        try:
            client = get_groq_client(api_key)
            with st.spinner("Comparing styles…"):
                comparison = generate_style_comparison(
                    client, room_type, dimensions, styles, float(budget), model=model
                )
            st.markdown(comparison)
            st.download_button(
                "Download comparison",
                data=comparison,
                file_name="style_comparison.md",
                mime="text/markdown",
            )
        except Exception as exc:
            st.error(f"Comparison failed: {exc}")


def render_history_tab() -> None:
    """Show SQLite design history."""
    init_database()
    records = fetch_design_history(limit=15)
    if not records:
        st.info("No saved designs yet. Generate a design to build your history.")
        return

    for rec in records:
        label = (
            f"#{rec['id']} · {rec['created_at']} · {rec['room_type']} · "
            f"{rec['style']} · ₹{rec['budget']:,.0f} · {rec['dimensions']}"
        )
        with st.expander(label):
            report = fetch_design_by_id(rec["id"])
            if report:
                st.markdown(report[:2000] + ("…" if len(report) > 2000 else ""))
                st.download_button(
                    "Download full report",
                    data=report,
                    file_name=f"design_{rec['id']}.md",
                    mime="text/markdown",
                    key=f"dl_{rec['id']}",
                )


if __name__ == "__main__":
    main()
