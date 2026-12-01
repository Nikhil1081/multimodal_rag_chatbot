<div align="center">

# B.Tech Multimodal Study RAG Assistant

**An AI-powered multimodal study companion for B.Tech students — index PDFs, typed notes, handwritten pages, and technical diagrams, then generate structured, citation-backed university exam answers.**

[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React_18-20232A?style=for-the-badge&logo=react&logoColor=61DAFB)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?style=for-the-badge&logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![Tailwind CSS](https://img.shields.io/badge/Tailwind_CSS-0F172A?style=for-the-badge&logo=tailwind-css&logoColor=38BDF8)](https://tailwindcss.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Gemini API](https://img.shields.io/badge/Google_Gemini-4285F4?style=for-the-badge&logo=google&logoColor=white)](https://ai.google.dev/)

[Features](#-features) • [Architecture](#-architecture) • [Quick Start](#-quick-start-fastapi--react) • [API Reference](#-api-reference) • [Streamlit Deployment](#-streamlit-app--cloud-deployment)

</div>

---

## ✨ Features

| Capability | Details |
| :--- | :--- |
| **Multimodal Knowledge Base** | Ingest **PDFs** (page-by-page extraction via `pypdf`), **handwritten notes & diagrams** (vision extraction via Gemini), and **typed notes**. |
| **Exam-Mode RAG Answers** | Structured responses tailored to **`short` (2-mark)**, **`5_mark`**, **`10_mark`**, **`detailed`**, and **`numerical`** modes—including Definitions, Working, Examples, and a **5-MCQ + 2-Numerical Quiz**. |
| **Grounded Citations & Fallback** | Retrieves top-$K$ cosine-similar chunks from SQLite (`float32` packed embeddings) with `[source: <name> p.<page>]` citations, or falls back cleanly to standard engineering knowledge when no context is indexed yet. |
| **Real-Time Streaming & Voice** | Supports Server-Sent Events (`GET /chat/stream`) and browser Web Speech API voice-to-text in the React UI. |
| **Windows-Friendly Pure-Python Stack** | Uses `requests`, `sqlite3`, and `pypdf` without heavy compiled vector-DB or gRPC dependencies. |
| **Two Ready-to-Use Frontends** | Dark-themed **React + Vite + Tailwind** app (`frontend/`) for local full-stack usage, plus an all-in-one **Streamlit** app (`streamlit_app.py`) with built-in Login / Register / Forgot-password / Guest access. |

---

## 🏗 Architecture

```mermaid
flowchart LR
    U["Student (React UI / Streamlit)"] -->|"PDF / Notes / Handwritten Image"| ING["Ingestion Pipeline"]
    ING -->|"Vision OCR (Images) / Text Split"| CHK["Chunker (1200 chars, 200 overlap)"]
    CHK -->|"embedContent / batchEmbedContents"| GEM["Google Gemini REST API"]
    GEM -->|"L2-normalized float32 vectors"| DB[("SQLite (document_chunks)")]

    U -->|"Question + Subject + Exam Mode"| RAG["RAG Pipeline"]
    RAG -->|"Embed Query"| GEM
    RAG -->|"Top-K Cosine Similarity"| DB
    DB -->|"Retrieved Chunks + Metadata"| RAG
    RAG -->|"System Prompt + Context"| GEM
    GEM -->|"Streamed / Structured Exam Answer"| U
```

---

## 📁 Project Structure

```text
btech-ai-study/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI routes (/health, /subjects, /ingest/*, /chat*)
│   │   ├── config.py            # Pydantic Settings loader (reads backend/.env)
│   │   ├── db.py                # SQLite schema & chunk/embedding persistence
│   │   ├── chunking.py          # Paragraph-aware sliding window text chunker
│   │   ├── embedding_store.py   # L2 normalization, float32 packing & top-k cosine search
│   │   ├── gemini_service.py    # Pure-requests Gemini REST client + model fallback discovery
│   │   ├── pdf_processor.py     # Page-by-page PDF text extractor (pypdf)
│   │   ├── rag_pipeline.py      # Exam-coach prompts & retrieval orchestration
│   │   └── schemas.py           # Request/response Pydantic models
│   ├── .env.example
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   └── FormattedMessage.tsx
│   │   ├── App.tsx              # Dark-themed workspace UI (ingest + streaming chat)
│   │   ├── api.ts               # Typed REST & SSE client
│   │   ├── types.ts
│   │   └── styles.css
│   ├── .env.example
│   └── package.json
├── .streamlit/config.toml       # Dark tech Streamlit theme
├── streamlit_app.py             # Standalone Streamlit app + SQLite user auth
└── requirements.txt             # Root dependencies for Streamlit deployment
```

---

## 🚀 Quick Start (FastAPI + React)

### 1. Configure & Run Backend

Create `backend/.env` from `backend/.env.example` and add your Gemini API key:

```powershell
cd backend
Copy-Item .env.example .env
# Edit backend/.env and set GEMINI_API_KEY=<your_key>
```

Create a virtual environment, install dependencies, and start Uvicorn:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m uvicorn app.main:app --reload --port 8001
```

> **Tip:** Open **http://localhost:8001/docs** for interactive Swagger API documentation. If you run the backend on port `8000` instead of `8001`, update `VITE_BACKEND_URL` in `frontend/.env` to match.

### 2. Configure & Run Frontend

```powershell
cd frontend
Copy-Item .env.example .env
# Ensure VITE_BACKEND_URL=http://localhost:8001 (or your backend port)
npm install
npm run dev
```

Open **http://localhost:5173/** in your browser.

---

## 🔌 API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Health check (`{"ok": true}`) |
| `GET` | `/subjects` | List distinct indexed subjects |
| `GET` | `/debug/settings` | Non-secret active model & CORS config |
| `POST` | `/ingest/text` | Chunk, embed, and store typed study notes |
| `POST` | `/ingest/pdf` | Extract PDF text per page, chunk, embed, and store |
| `POST` | `/ingest/image` | Extract handwritten notes or describe diagrams via Gemini Vision |
| `POST` | `/chat` | Synchronous RAG exam answer with `chunks_used` citations |
| `GET` | `/chat/stream` | Server-Sent Events (`event: token` / `event: done`) streaming chat |

---

## ☁️ Streamlit App & Cloud Deployment

`streamlit_app.py` provides a self-contained single-service alternative with **Login / Register / Forgot Password** (stored in local SQLite `data/auth.db` with salted hashes) and a **Continue as guest** mode.

### Deploy the React frontend to Firebase and API to Render

Firebase Hosting serves the React site; it does not run this Python API. This setup deploys the FastAPI backend to Render and gives it a persistent disk for the SQLite index.

1. Push this project to a GitHub repository. Create a Firebase project in the [Firebase Console](https://console.firebase.google.com/) and install/login to the Firebase CLI:

   ```powershell
   npm install -g firebase-tools
   firebase login
   firebase projects:list
   ```

2. In Render, create a **Blueprint** from the GitHub repository and deploy the `render.yaml` service. In the new service's environment settings, set:
   - `GEMINI_API_KEY` to your Google AI Studio key.
   - `CORS_ORIGINS` to both Firebase Hosting origins, separated by a comma: `https://YOUR_PROJECT_ID.web.app,https://YOUR_PROJECT_ID.firebaseapp.com`.

   Render exposes the API URL after deployment, for example `https://btech-ai-study-api.onrender.com`. Confirm it responds at `/health`.

3. From the project root in PowerShell, build with the real Render API URL and deploy Firebase Hosting:

   ```powershell
   $env:VITE_BACKEND_URL = "https://YOUR_RENDER_SERVICE.onrender.com"
   npm --prefix frontend install
   npm --prefix frontend run build
   firebase deploy --project YOUR_FIREBASE_PROJECT_ID --only hosting
   ```

   The deployed site is available at `https://YOUR_PROJECT_ID.web.app`. If you change the API URL, rebuild and redeploy the frontend; Vite embeds `VITE_BACKEND_URL` at build time.

The Render blueprint uses a **paid Starter web service** and a 1 GB persistent disk. Render's free service does not provide persistent disks; without one, the SQLite index can be lost when the service restarts or redeploys. The Gemini key is configured as a Render secret and is never placed in the frontend.

### Run Locally

Use an environment matching the root `requirements.txt` (`pydantic<2`), and set `GEMINI_API_KEY` as an environment variable or in `.streamlit/secrets.toml`:

```powershell
pip install -r requirements.txt
$env:GEMINI_API_KEY = "<your_key>"
streamlit run streamlit_app.py
```

### Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. In **Streamlit Community Cloud**, create a new app pointing to:
   - **Branch:** `main`
   - **Main file path:** `streamlit_app.py`
3. Add **Secrets** under **App → Settings → Secrets**:

```toml
GEMINI_API_KEY = "<your_key>"

# Optional overrides
# GEMINI_MODEL = "gemini-1.5-pro"
# GEMINI_EMBEDDING_MODEL = "embedding-001"
```

> **Note:** Streamlit Community Cloud does not guarantee persistent local disk across rebuilds/restarts; use an external database/auth provider for production persistence.

---

## ⚙️ Environment Variables

| Variable | Location | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `GEMINI_API_KEY` | `backend/.env` / Streamlit Secrets | `""` | Google AI Studio API key (required for embeddings & chat) |
| `GEMINI_MODEL` | `backend/.env` | `gemini-1.5-pro` | Primary generation model (auto-discovers fallbacks if unavailable) |
| `GEMINI_EMBEDDING_MODEL` | `backend/.env` | `embedding-001` | Embedding model (auto-discovers fallbacks if unavailable) |
| `CORS_ORIGINS` | `backend/.env` | `http://localhost:5173` | Comma-separated allowed frontend origins |
| `DATABASE_URL` | `backend/.env` | `sqlite:///./data/app.db` | SQLite storage path for chunks & embeddings |
| `VITE_BACKEND_URL` | `frontend/.env` | `http://localhost:8000` | Backend URL consumed by the React frontend |
