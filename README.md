# DecorGenie – AI Interior Design Assistant

DecorGenie is a beginner-friendly **Generative AI** web application that helps you design and decorate rooms based on your preferences. Enter your room details, and the AI generates furniture placement, color palettes, lighting ideas, decor suggestions, budget allocation, a step-by-step makeover plan, and maintenance tips—tailored for **Indian homes**.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-red)
![Groq](https://img.shields.io/badge/Groq-API-orange)

---

## Features

- **Personalized room design** – Living room, bedroom, kitchen, home office, and more
- **7+ output sections** – Furniture, colors, lighting, decor, budget, makeover plan, maintenance
- **Indian budget context** – Budget in ₹ with practical allocations
- **Direct LLM generation** – Groq chat API with structured prompts (no RAG or vector search)
- **Export reports** – Markdown, plain text, PDF (reportlab), DOCX (python-docx)
- **Design history** – SQLite database of past generations
- **Style comparison** – Compare multiple design styles side by side
- **Cost estimator** – Rough furniture category breakdown by room type
- **Light / dark theme** – Toggle in the sidebar
- **Streamlit Cloud ready** – Deploy from GitHub with secrets

---

## Technology Stack

| Layer | Technology |
|-------|------------|
| Language | Python 3.10+ |
| UI | Streamlit |
| AI | Groq API (`llama-3.3-70b-versatile`, configurable) |
| Approach | Direct prompt → Groq chat completion (no RAG) |
| Config | python-dotenv |
| Database | SQLite (design history) |
| Exports | reportlab (PDF), python-docx (DOCX) |

---

## How It Works (No RAG)

DecorGenie does **not** use retrieval-augmented generation (RAG), LangChain, FAISS, or document embeddings. Each request:

1. Collects your form inputs (room type, dimensions, style, budget, etc.)
2. Builds a structured prompt from a fixed template
3. Sends the prompt to the Groq API with a system message
4. Displays the model’s Markdown response

This keeps the app simple, fast, and easy for beginners to understand and extend.

---

## Folder Structure

```
decor_genie/
├── app.py                      # Main Streamlit application
├── requirements.txt            # Python dependencies
├── .env.example                # Environment variable template
├── README.md                   # This file
└── exports/
    ├── design_history.db       # Created at runtime (SQLite)
    └── generated_reports/      # Saved .md / .txt reports
```

---

## Installation

### 1. Clone or download the project

```bash
cd decor_genie
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Copy the example file and add your Groq API key:

```bash
copy .env.example .env    # Windows
# cp .env.example .env    # macOS / Linux
```

Edit `.env`:

```env
GROQ_API_KEY=your_actual_groq_api_key_here
```

### 5. Obtain a Groq API key

1. Visit [https://console.groq.com](https://console.groq.com)
2. Sign up or log in
3. Go to **API Keys** and create a new key
4. Paste the key into your `.env` file

---

## How to Run

From the `decor_genie` directory:

```bash
python -m streamlit run app.py
```

The app opens in your browser (default: `http://localhost:8501`).

---

## Usage

1. Fill in **room type**, **dimensions**, **design style**, and **budget (₹)**
2. Describe **existing furniture**, **preferred colors**, and any **special requirements**
3. Click **Generate Design**
4. Review the Markdown report and **download** as MD, TXT, PDF, or DOCX
5. Use **Compare Styles** or **Design History** tabs for more options

---

## Example Screenshots

> Add screenshots after running the app locally.

| Home | Generated design |
|------|------------------|
| _Screenshot: form with room inputs_ | _Screenshot: AI design report with export buttons_ |

| Style comparison | Design history |
|------------------|----------------|
| _Screenshot: Compare Styles tab_ | _Screenshot: History tab with saved reports_ |

---

## Deployment

### Streamlit Community Cloud

1. Push the project to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your repository
4. Set **Main file path** to `app.py`
5. Add **Secrets** in TOML format:

```toml
GROQ_API_KEY = "your_groq_api_key_here"
```

6. Deploy

### Local & GitHub

- Keep `.env` out of version control (use `.env.example` only)
- `exports/` and `design_history.db` are created automatically at runtime

---

## Future Enhancement Roadmap

- [ ] Voice input for hands-free form filling
- [ ] Multi-language support (Hindi, Tamil, etc.)
- [ ] Enhanced shopping links and marketplace integration
- [ ] Collaborative design sharing

---

## Configuration

| Setting | Location | Default |
|---------|----------|---------|
| Groq model | Sidebar → "Groq model" | `llama-3.3-70b-versatile` |
| API key | `.env` → `GROQ_API_KEY` | — |
| Max tokens | `app.py` → `MAX_TOKENS` | `4096` |
| Temperature | `app.py` → `TEMPERATURE` | `0.7` |

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `GROQ_API_KEY not found` | Create `.env` from `.env.example` and add your key |
| API error / rate limit | Check key validity and Groq console quotas |
| PDF/DOCX export fails | Run `pip install reportlab python-docx` |
| Empty response | Try again or switch model in the sidebar |

---

## License

This project is provided for educational purposes. Feel free to extend and deploy for learning or portfolio use.

---

**DecorGenie** – *Your AI-powered interior design companion for beautiful Indian homes.* 🏠✨
