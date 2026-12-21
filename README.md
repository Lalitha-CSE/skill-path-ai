# Skill Path AI

## 🚀 Live Demo
[Click here to try Skill Path AI](https://skill-path-ai-y2ht.onrender.com)

## 📌 About the Project
Skill Path AI is a Flask-based learning assistant
that provides relevant answers from a curated knowledge base.

💻 **GitHub Repository:** [View Source Code](https://github.com/Lalitha-CSE/skill-path-ai)


# Skill Path AI

AI/ML student learning companion and knowledge-based question-answering agent.

**Tagline:** Learn. Build. Grow.

Students can ask questions about Python, Artificial Intelligence, Machine
Learning, Data Science, AI projects, interview preparation, internships,
GitHub, and career roadmaps. The agent searches its local JSON knowledge base,
identifies the most relevant note using TF-IDF and cosine similarity, shows the
source note, and provides an answer based on that source.

This is a working full-stack application — not a static demo. The built-in
knowledge-base mode runs locally without an API key or internet connection
after dependencies are installed. PDF/RAG mode also runs completely free and
offline using local scikit-learn TF-IDF and cosine similarity — no API key
and no internet access required after dependencies are installed.

## Folder structure

```
skill-path-ai/
├── app.py                    # Flask application (knowledge base + PDF/RAG routes)
├── requirements.txt          # Python dependencies
├── README.md                 # This file
├── render.yaml               # Render deployment blueprint
├── .gitignore                # Git ignore rules
├── data/
│   └── knowledge.json        # Starter knowledge base (25 notes)
├── utils/
│   ├── __init__.py
│   ├── knowledge_agent.py    # TF-IDF + cosine similarity retrieval agent
│   ├── pdf_utils.py          # PDF text extraction + chunking
│   └── rag.py                # Embeddings + retrieval + LLM answering (RAG)
├── templates/
│   ├── index.html            # Home page with Q&A + PDF upload
│   └── about.html            # About page
├── static/
│   ├── css/
│   │   └── style.css         # Styles
│   ├── js/
│   │   └── script.js         # Frontend interactivity
│   └── images/               # (reserved for future images)
└── tests/
    └── test_agent.py         # Unit tests
```

## Prerequisites

- Python 3.9 or higher (Python 3.13 recommended)
- pip (comes with Python)
- Visual Studio Code (optional, recommended)

No Node.js is required.

## Windows VS Code setup

1. Open VS Code.
2. Select **File > Open Folder** and choose `C:\KIET PROJECTS\skill path AI`.
3. Open a terminal in VS Code (**Terminal > New Terminal**).

## Virtual environment

Create and activate a virtual environment:

```powershell
# Create the virtual environment
python -m venv .venv

# Activate it (Windows PowerShell)
.\.venv\Scripts\Activate.ps1
```

If activation is blocked by PowerShell execution policy, run once:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Then re-run the activation command.

## Install dependencies

With the virtual environment activated:

```powershell
pip install -r requirements.txt
```

## Launch the application

With the virtual environment activated:

```powershell
python app.py
```

Open your browser to:

```
http://127.0.0.1:5000
```

The About page is at `http://127.0.0.1:5000/about`.

### Running on a production-style WSGI server

- **Windows (local):** `python app.py` runs Flask's dev server, or use Waitress (cross-platform):
  ```powershell
  waitress-serve --listen=127.0.0.1:5000 app:app
  ```
- **Linux / Render:** the app is served with **Gunicorn** (1 worker) via `render.yaml`. Gunicorn does not run on Windows because it uses Unix-only modules.

## Deploying on Render

Render deploys directly from this repository (see `render.yaml`):

1. Push your code to GitHub.
2. In the Render dashboard, create a **Web Service** connected to the repo, or apply the blueprint:
   ```bash
   # optional, if you have the Render CLI
   render deploy
   ```
3. The build installs Python dependencies from `requirements.txt`. No OpenAI,
   PyTorch, or `sentence-transformers` is installed, keeping the build small and
   avoiding out-of-memory on Render's free tier.

### Memory / plan note

PDF/RAG runs on local scikit-learn TF-IDF, so no large model weights or API
calls are needed. This avoids the out-of-memory crashes that a local PyTorch /
`sentence-transformers` model caused on Render's free tier (512 MB). The
built-in knowledge base works without any API key.


## PDF Question Answering (completely free, no API key)

PDF/RAG answers use only the uploaded document and local scikit-learn TF-IDF:

1. **Extract** text from the PDF (`pypdf`).
2. **Chunk** the text into overlapping segments.
3. **Vectorize** each chunk locally with `TfidfVectorizer` (no API call).
4. **Retrieve** the top-k most similar chunks for your question using cosine
   similarity.
5. **Answer** extractively from the retrieved chunk text — no LLM, no paid API.

Upload a PDF, choose the **Uploaded PDF** source, and ask a question. If the
answer is not in the document, the app says so.


### How it works under the hood

- `utils/pdf_utils.py` extracts text and splits it into sentence-aware chunks
  (default 500 chars with 50-char overlap).
- `utils/rag.py` stores chunks + TF-IDF vectors in memory and retrieves the most
  similar chunks per question, then returns the relevant chunk text as the
  answer. No external model or paid API is involved.
- The RAG index is in-memory per process and holds one active uploaded PDF at
  a time. It is cleared on server restart (fine for demos; use a persistent
  store for multi-user/production use). Run the web app with a single worker
  so the in-memory index is shared with requests.

## Run the tests

With the virtual environment activated:

```powershell
python -m unittest discover -s tests -v
```

## How to add or edit knowledge notes

Edit `data/knowledge.json`. Each note needs these fields:

- `id` — unique identifier (e.g. `py-001`)
- `topic` — short topic title
- `keywords` — comma-separated keywords used for matching
- `text` — the answer text returned to the student
- `status` — `verified` for reviewed content, `draft` for unreviewed content

Restart `python app.py` after changing the knowledge base so Flask reloads it.

## Known limitations

- Knowledge-base answers come only from `data/knowledge.json`; PDF answers
  come only from the uploaded document.
- The similarity score measures textual/semantic relevance, not factual
  correctness. Always verify answers for coursework.
- The RAG index is in-memory per process (one active PDF at a time) and is
  cleared on restart; it is not shared across workers or persistent.
- PDF text extraction does not work on scanned/image-only PDFs (no text layer).
- PDF/RAG answers run locally with no API key; the knowledge base works without it.
- Some knowledge notes are marked as drafts and carry a warning.
- Roadmaps and career guidance are general suggestions, not personalized plans.
