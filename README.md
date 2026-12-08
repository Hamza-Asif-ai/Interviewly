# 🎤 Interviewly — AI Interview Buddy & Performance Analyzer

A multimodal, career-readiness platform that pairs **retrieval-augmented question generation** (RAG) with **speech + computer-vision performance analysis**. Interviewly reads a candidate's actual CV, generates a tailored, hallucination-free interview prep guide grounded strictly in that CV, then scores a recorded practice answer across **Content**, **Speech**, and **Visual** delivery — instantly, at scale, and privacy-first.

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?logo=fastapi)
![Gradio](https://img.shields.io/badge/UI-Gradio-FF7C00?logo=gradio)
![Whisper](https://img.shields.io/badge/Speech-OpenAI%20Whisper-412991?logo=openai)
![MediaPipe](https://img.shields.io/badge/Vision-MediaPipe%20%2B%20OpenCV-00A67E)
![ChromaDB](https://img.shields.io/badge/RAG-ChromaDB-6E56CF)
![Gemini](https://img.shields.io/badge/LLM-Gemini%20(OpenAI--compatible)-4285F4?logo=google)
![Docker](https://img.shields.io/badge/Deploy-Docker-2496ED?logo=docker&logoColor=white)
![Render](https://img.shields.io/badge/Deploy-Render-FF3D00?logo=render&logoColor=white)
![Platform](https://img.shields.io/badge/Platform-Web%20%2F%20Jupyter%20%2F%20Docker-lightgrey)
![Tests](https://img.shields.io/badge/tests-118%20passing-brightgreen)

---

## 📋 Table of Contents

- [Project Overview](#-project-overview)
- [Technology Stack](#️-technology-stack)
- [Two Engines](#-two-engines)
- [Fast Mode](#-fast-mode)
- [Pipeline Architecture](#-pipeline-architecture)
- [Configuration](#️-configuration)
- [Anti-Hallucination Design](#-anti-hallucination-design)
- [Testing & Validation](#-testing--validation)
- [System Architecture](#-system-architecture)
- [How to Run](#-how-to-run)
- [Project Structure](#-project-structure)
- [Calibration & Tuning](#-calibration--tuning)
- [Known Limitations](#-known-limitations)
- [Troubleshooting](#-troubleshooting)
- [Real-World Applications](#-real-world-applications)
- [Author](#-author)

---

## 📌 Project Overview

Generic question banks don't prepare anyone for a specific role at a specific company, and self-recorded practice answers are hard to judge objectively without a coach in the room. Interviewly closes both gaps:

1. **Prep Engine** — a **RAG pipeline** over the candidate's CV, job description, and company overview writes questions and STAR answers that are *traceable back to real CV facts*, with **zero invented jobs, tools, or metrics**.
2. **Practice Engine** — a recorded practice answer is run through **NLP, acoustic, and computer-vision analysis** to produce an objective, weighted diagnostic scorecard plus concrete coaching feedback.

### 🎯 Objectives

- Generate a personalized interview prep guide grounded ONLY in the candidate's actual CV
- Produce full STAR-format (Situation, Task, Action, Result) model answers aligned to the target JD and company — each capped at 3 sentences for fast, focused delivery
- Analyze a practice interview video across three independent dimensions: **Content**, **Speech**, and **Visual delivery**
- Return a weighted scorecard with concrete strengths, weaknesses, and improvement tips — not just a number
- Keep demos honest: **Fast Mode** serves clearly labelled demo data; real analysis returns `503` instead of silently substituting cached answers
- Export the prep guide as a downloadable PDF

---

## 🛠️ Technology Stack

| Component | Technology |
|---|---|
| Backend API | FastAPI + Uvicorn |
| Web UI | Gradio (mounted on the FastAPI app at `/`) |
| LLM (Q&A generation, JSON repair, scoring review) | Google Gemini via an OpenAI-compatible endpoint, with an automatic model-fallback chain (any OpenAI-compatible base URL works) |
| Speech-to-Text | OpenAI Whisper (local, model size configurable), with an optional Whisper-API fallback |
| RAG / Embeddings | ChromaDB (ephemeral, per-request collections) + Sentence-Transformers (`all-MiniLM-L6-v2`, lazy-loaded once) |
| Audio Analysis | librosa (VAD via RMS energy, pitch via `pyin`) + soundfile |
| Video Analysis | OpenCV + MediaPipe Holistic (Face Mesh + Pose) |
| Database | SQLite via SQLAlchemy (Users → Sessions → PrepGuides / PracticeVideos → AnalysisReports) |
| Document Parsing | pdfplumber (PyPDF2 fallback), python-docx |
| PDF Export | fpdf2 with a DejaVu Unicode font when available, Arabic shaping and RTL display |
| Deployment | Docker + docker-compose, one-command deploy on Render |
| Language | Python 3.11 |
| Notebook | Jupyter (`notebooks/Interviewly_Demo.ipynb`) |

---

## 🎯 Two Engines

### 1️⃣ Prep Engine
**Input:** CV (PDF / DOCX / TXT) + Job Description + Company Overview

**Pipeline:** CV, JD, and company text are chunked, embedded, and stored in an ephemeral ChromaDB collection per request; query-ranked, source-scoped context plus a section-labeled *"verified facts"* sheet parsed from the CV are handed to the LLM under a strict grounding prompt. The full job description is kept so explicit requirements are not silently dropped. Every model attempt is capped by `LLM_TIMEOUT` and the fallback chain by `LLM_TOTAL_TIMEOUT`. If no model works, the API returns `503`; it never silently substitutes `data/prep_guide_fallback.json`.

**Output:** an exportable preparation guide containing:
- **5 technical questions** tailored to the JD, each with a short STAR model answer (≤3 sentences)
- **3 behavioral questions** aligned to the company's stated values, each with a short STAR model answer
- **5 company-specific positioning tips**
- **5 skill-gap items** (skills the JD wants that the CV doesn't show)
- A downloadable, styled PDF of the whole guide

### 2️⃣ Practice / Analysis Engine
**Input:** a recorded practice-interview video (upload or webcam)

**Output:** a diagnostic scorecard with:

| Dimension | Weight | Signals Analyzed |
|---|---|---|
| **Content** | 40% | STAR structure, relevance to the prompt, conciseness, filler-word penalty |
| **Speech** | 30% | Speaking rate (WPM), pause ratio, pitch variation, an LLM/heuristic clarity score |
| **Visual** | 30% | Face-detection %, eye-contact %, posture stability, head-movement stability |

Plus: strengths, weaknesses, and improvement tips generated by the LLM (or a deterministic fallback when no API key is configured), each tied to a concrete metric.

---

## ⚡ Fast Mode

Built for live demos and uptime: **a one-click instant-demo toggle on both tabs.**

| Tab | Fast Mode behavior | Latency |
|---|---|---|
| **Prep Engine** | Skips the LLM entirely; serves `data/prep_guide_fallback.json` | **~0.5 s** |
| **Practice Engine** | Skips Whisper/MediaPipe; serves `data/practice_scorecard_fallback.json` (pre-saved demo scorecard + review + transcript) | **< 1 s** |

Fast Mode is opt-in and every output is labelled `DEMO DATA`. Real generation and analysis do not use these files on failure; they report the error instead.

---

## 🤖 Pipeline Architecture

### Prep Engine Pipeline:
```
CV (PDF/DOCX/TXT) → Text Extraction (pdfplumber → PyPDF2 fallback)
→ Section-Labeled "Verified Facts" Sheet (regex-repairs flattened two-column CV rows)
→ Chunk + Embed (Sentence-Transformers, @lru_cache loaded once) CV / JD / Company text
→ ChromaDB Retrieval (per-session collection)
→ LLM Generation (25 s timeout, JSON-only, model-fallback chain, retry + auto-repair)
→ Guide Validation (rejects empty/placeholder sections)
→ SQLite + PDF export   |   on timeout/failure → 503 (Fast Mode is opt-in only)
```

### Practice Engine Pipeline:
```
Video Upload → ffmpeg Audio Extraction (16 kHz mono WAV)
→ ┌─ Whisper Transcription (local, language auto-detected) → faithful English translation for LLM review only
   ├─ librosa Audio Analysis on the original transcript + audio        [parallel]
   └─ OpenCV + MediaPipe Video Analysis (face, eye contact, posture)     [parallel]
→ Weighted Scorecard (Content 40% / Speech 30% / Visual 30%)
→ LLM Review (strengths / weaknesses / improvement tips) → SQLite
→ Extracted audio deleted after analysis; the staged practice video is kept for the session for re-scoring and removed on clear/replace or by retention cleanup
```

---

## ⚙️ Configuration

### LLM, Timeout & Prep Engine (`.env` / `app/config.py`)
| Setting | Default | Why |
|---|---|---|
| `OPENAI_API_KEY` | — | Any OpenAI-compatible key (ships configured for Google Gemini's OpenAI-compatible endpoint) |
| `OPENAI_BASE_URL` | `https://generativelanguage.googleapis.com/v1beta/openai/` | Gemini's OpenAI-compatible endpoint (swap for another provider if needed) |
| `LLM_MODEL` | `gemini-3.8-flash` | Primary model; Render env should set this; see **Model fallback** below |
| `LLM_MODEL_FALLBACKS` | `gemini-3.8-flash,gemini-3.6-flash,gemini-3.5-flash-lite` | Comma-separated env-configurable fallback chain |
| `LLM_TIMEOUT` | `25` | Per-model timeout in seconds |
| `LLM_TOTAL_TIMEOUT` | `75` | Total budget across all fallback models in one call |
| `PREP_MAX_TOKENS` | `8192` | Caps each LLM response, including JSON-repair retries |
| `PREP_RETRIES` | `2` | Full regeneration attempts if the model returns invalid/truncated JSON |

#### Model fallback chain
`app/services/llm.py` strips any `models/` prefix and tries candidates in order until one returns content:
1. `LLM_MODEL` (primary)
2. `LLM_MODEL_FALLBACKS` in the order supplied by the environment

Model names were checked against Google's official Models page. On Render, update `LLM_MODEL` to a currently available model rather than a retired 1.5/2.x name. If **every** candidate fails, the API returns `503` with instructions to enable Fast Mode; it never silently substitutes guide data.

### Speech (`app/services/transcription.py`, `audio_analysis.py`)
| Setting | Default | Why |
|---|---|---|
| `WHISPER_MODEL` | `base` | Local Whisper model size — `tiny`/`base`/`small`; larger models reduce proper-noun errors at higher CPU/RAM cost |
| `WHISPER_LANG` | (auto) | Default Whisper language (`en`/`ur`); per-request UI/API selection overrides it |
| `WHISPER_INITIAL_PROMPT` | interview vocabulary prompt | Domain prompt that biases decoding toward education, finance, sports, and career terms without changing the audio |
| `WHISPER_BEAM_SIZE` | `5` | Local decoding beam width; higher values can improve accuracy at extra CPU time |
| `WHISPER_API_ENABLED` | `false` | When `true`, skips the local model and uses the Whisper API directly |
| Translation | automatic | Non-English transcripts get a faithful English translation for LLM review; all metrics use the original transcript |
| VAD threshold | 30th-percentile RMS × 0.6 | Separates voiced speech from silence without a video-dependent noise floor |
| `pyin` pitch range | 50–500 Hz | Human speaking-voice fundamental-frequency range |

### Vision (`app/services/video_analysis.py`)
| Setting | Default | Why |
|---|---|---|
| Sampling rate | 1 frame/sec | Enough temporal resolution for posture/eye-contact trends, not all frames |
| `EYE_CONTACT_YAW_CONE` / `PITCH_CONE` | 25° / 20° | Head-pose cone (via `solvePnP`) counted as "looking at camera" |
| MediaPipe `model_complexity` | 0 | Fastest Holistic variant; keeps CPU-only inference practical on Render |

### Uploads
| Setting | Default | Why |
|---|---|---|
| `MAX_UPLOAD_MB` | 50 | Caps CV and video upload size; larger uploads get HTTP 413. Streamed to disk in chunks |
| `MAX_INPUT_CHARS` | 20000 | Caps extracted CV/JD/company and question-prompt text |
| `RAG_CONTEXT_CHARS` / `RAG_MAX_CHUNKS` | 4000 / 8 | Bounds prompt context size per source |
| Allowed CV types | `.pdf .docx .doc .txt` | Legacy `.doc` returns a clear save-as `.docx`/`.pdf` error |
| Allowed video types | `.mp4 .mov .avi .mkv .webm` | — |

### Reliability, concurrency, retention & privacy
| Setting | Default | Why |
|---|---|---|
| `RATE_LIMIT_PER_MINUTE` | `20` | Per-client cap on expensive `POST /prep/generate`, `POST /practice/upload` and Gradio `call`/`run`/`queue` POST routes; UI/health polling is never rate-limited |
| `MAX_CONCURRENT_ANALYSES` | `2` | Single bounded semaphore shared by the API and Gradio handlers |
| `TRUSTED_PROXY_IPS` | (empty) | Comma-separated proxies allowed to set `X-Forwarded-For`; behind Render's Cloudflare edge, `CF-Connecting-IP` is used automatically from the proxy peer |
| `CORS_ORIGINS` | (empty) | Comma-separated allowed browser origins; empty means localhost only |
| `RETENTION_HOURS` | `168` | SQLite records and orphaned uploads older than this are deleted on startup and periodically |
| `RETENTION_INTERVAL_HOURS` | `6` | How often the background retention task runs |
| `PDF_TTL_HOURS` | `48` | Generated PDFs older than this are deleted before each export and during retention cleanup |
| `PDF_FONT_PATH` | (auto) | Optional path to a DejaVu Unicode `.ttf`; no font is bundled or claimed |

Uploaded CVs and practice videos are kept staged for the active session so users can iterate on the job description and company overview, or re-score the same recording against a different question, without re-uploading. They are deleted when the user clears or replaces the upload, or when retention cleanup expires them; extracted audio is still deleted after analysis. The text extracted from the uploaded CV is sent to the configured LLM provider along with the transcript and pasted text for scoring/guide generation; scorecards, transcripts and guides are retained only until the configured retention window expires.

---

## 🛡️ Anti-Hallucination Design

The Prep Engine's biggest risk is a confident, fabricated answer. Several layers guard against it:
- **Verified Facts Sheet** — the raw CV is split into labeled sections (`EXPERIENCE`, `SKILLS`, `CERTIFICATIONS`, …) before it ever reaches the LLM, so a certification can't be mistaken for a job.
- **Two-column flattening repair** — CVs from a two-column PDF template often flatten into garbled lines; targeted regexes reconstruct which employer, role, and date belong together instead of letting the LLM guess.
- **Explicit "I don't have direct experience…" fallback** — the system prompt requires this exact phrasing when the CV has no relevant example, rather than inventing one.
- **Guide validation** — every generated guide must have non-empty, non-placeholder content in every required section; a failing guide triggers an automatic regeneration.
- **JSON-repair loop** — invalid JSON (truncated, wrapped in commentary) triggers a scoped re-prompt, then a lenient brace-matching salvage parse, before any fallback is served.

---

## 📊 Testing & Validation

| Test | Method | Result |
|---|---|---|
| Filler-word detection | Word-boundary regex counts on hand-written transcripts (`tests/test_analysis.py`) | Roman-Urdu/English mix (`um`, `like`, `matlab`, `yaani`) counted independently, never double-counted |
| Scorecard weighting | Fixed sample metrics through `build_scorecard()` | Confirms 40/30/30 weighting + penalty terms land in the 0–10 range |
| CV chunking | Long synthetic text through `_chunk_text()` | Chunk size stays within limit with expected overlap |
| CV parsing | Real `.txt`/`.pdf` fixtures + unsupported/missing files | `CVParseError` is raised cleanly, never an unhandled exception |
| Guide reduction | `PREP_SYSTEM_PROMPT` + demo guide fixtures | 5 technical + 3 behavioral questions, STAR answers ≤3 sentences |
| Fallback loader | `load_fallback_guide()` on the checked-in JSON | Returns a complete, validated 5+3+5+5 guide instantly |
| PDF export sanitization | Unicode-heavy LLM output through `sanitize_pdf_text()` | Renders safely in fpdf2's latin-1 core fonts |
| End-to-end pipeline | `notebooks/Interviewly_Demo.ipynb`, plus a live `/prep/generate` call | CV → Prep Guide → Scorecard using the same functions the API calls |

Run the suite with:
```bash
pytest tests/ -v
```

---

## 🏗️ System Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                Gradio UI  (Prep tab + Practice tab)               │
│        Fast Mode checkboxes → cached JSON demo outputs            │
│                    mounted on FastAPI at "/"                      │
└───────────────────────────────┬────────────────────────────────┘
                                 │
                        FastAPI routers
              ┌──────────────────┴──────────────────┐
              │                                      │
      /prep/generate, /prep/{id}          /practice/upload, /practice/{id}/report
              │                                      │
       PrepEngine (RAG + LLM, 25 s         Transcription + Audio + Video analysis
       timeout → 503; Fast Mode opt-in)              │
              │                                      │
      ChromaDB (embeddings)                 Whisper · librosa · MediaPipe
              │                                      │
              └──────────────┬───────────────────────┘
                              │
                    SQLite (Users, Sessions, PrepGuides,
                       PracticeVideos, AnalysisReports)
```

---

## 🚀 How to Run

### Option A — Docker (recommended for local)
```bash
cp .env.example .env   # add your OPENAI_API_KEY
docker-compose up --build
```
The Dockerfile installs `ffmpeg`, OpenCV system libs, pins `setuptools<82` (required by `openai-whisper`'s build), and installs `openai-whisper` before the rest of `requirements.txt`.

### Option B — Local virtual environment
```bash
python -m venv venv
venv\Scripts\activate          # Windows (macOS/Linux: source venv/bin/activate)
pip install --upgrade pip "setuptools<82" wheel
pip install --no-build-isolation openai-whisper
pip install --no-build-isolation -r requirements.txt
cp .env.example .env           # then paste your Gemini key into OPENAI_API_KEY
```

Configure your key — grab a free Gemini API key at [aistudio.google.com](https://aistudio.google.com/app/apikey). Running **without** a key does not silently serve fallbacks: real Prep returns `503`, real Practice uses clearly labelled heuristic scoring, and Fast Mode must be explicitly enabled for demo data.

### Run it
```bash
python run.py
# or
uvicorn app.main:app --host localhost --port 7860
```

Open **http://localhost:7860** for the Gradio UI, or call the REST API:

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Health check (`{"status": "ok"}`, ~50 ms) |
| `/prep/generate` | POST | Upload CV + JD + company overview → generate a prep guide |
| `/prep/{guide_id}` | GET | Fetch a previously generated guide |
| `/practice/upload` | POST | Upload a practice video → full analysis → scorecard |
| `/practice/{video_id}/report` | GET | Fetch a previously saved scorecard |

### Option C — Deploy on Render

1. Push this repo to GitHub.
2. In Render → **New** → **Web Service**, connect the repo.
3. Set:
   - **Runtime:** `Python 3`
   - **Build Command:** `pip install --upgrade pip "setuptools<82" wheel && pip install --no-build-isolation openai-whisper && pip install --no-build-isolation -r requirements.txt`
   - **Start Command:** `gunicorn app.main:app -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:$PORT --timeout 300 --workers 1` (or `python run.py`)
4. Add the **environment variables** from `.env.example` (see the *Render environment variables* note at the end of this README).
5. Render auto-provisions an `X-Forwarded-Proto`/`PORT`; the health check is already mounted at `/health`.

> Tip: Render's free tier is CPU-slim. Whisper/MediaPipe inference is slow at first boot while models download; use **Fast Mode** for demos and expect ~10–30 s for a full practice analysis until caching warms up.

---

## 📁 Project Structure

```
interviewly/
├── run.py                          # Entrypoint: launches FastAPI + Gradio on :7860
├── requirements.txt
├── Dockerfile                      # ffmpeg + OpenCV system deps, pinned setuptools
├── docker-compose.yml
├── .env.example                    # Copy to .env / set as Render env vars
├── notebooks/
│   └── Interviewly_Demo.ipynb      # Notebook walkthrough of the full pipeline
├── conftest.py
├── tests/
│   ├── test_prep.py                # CV parsing, chunking, prompts, demo guide, PDF
│   └── test_analysis.py            # Scoring, audio/text/video analysis
├── data/
│   ├── prep_guide_fallback.json    # Explicit Fast-Mode demo guide (5+3+5+5)
│   ├── practice_scorecard_fallback.json  # Fast-Mode demo scorecard
│   ├── uploads/                    # CV and practice-video staging for the active session
│   ├── pdfs/                       # Exported prep-guide PDFs
│   ├── chroma/                     # ChromaDB persistent embeddings
│   └── interviewly.db              # SQLite database
└── app/
    ├── main.py                     # FastAPI app + Gradio mount + lifespan DB init
    ├── config.py                   # Settings loaded from .env
    ├── database.py                 # SQLAlchemy engine/session setup
    ├── models.py                   # ORM: User, Session, PrepGuide, PracticeVideo, AnalysisReport
    ├── schemas.py                  # Pydantic request/response models
    ├── routers/
    │   ├── prep.py                 # /prep/* endpoints
    │   └── practice.py             # /practice/* endpoints
    ├── services/
    │   ├── cv_parser.py            # PDF/DOCX/TXT → plain text
    │   ├── prep_engine.py          # RAG + grounded LLM guide generation
    │   ├── llm.py                  # OpenAI-compatible client + model fallback + JSON repair
    │   ├── transcription.py        # ffmpeg + Whisper (local/API) + Urdu→English cleanup
    │   ├── text_analysis.py        # Filler words, WPM, STAR/relevance/conciseness
    │   ├── audio_analysis.py       # librosa: speaking rate, pauses, pitch, clarity
    │   ├── video_analysis.py       # OpenCV + MediaPipe: face, eye contact, posture
    │   ├── scoring.py              # Weighted scorecard + LLM review
    │   └── pdf_export.py           # fpdf2 prep-guide export + Unicode sanitizer
    └── ui/
        └── gradio_app.py           # Prep tab + Practice tab + Fast Mode toggles
```

---

## 🎯 Calibration & Tuning

- **Sparse or non-standard CV formats** — if the "verified facts" sheet comes out mostly unlabeled, add the relevant section header (e.g. `Experience`, `Skills`) to `_SECTION_HEADERS` in `prep_engine.py`.
- **Guide keeps failing validation** — raise `PREP_MAX_TOKENS` first; truncation is the most common cause of invalid JSON.
- **Clarity/speech scores look off** — the heuristic bands (120–180 WPM, 0.15–0.35 pause ratio, 20–80 Hz pitch std) in `audio_analysis.py` assume one clear speaker near the mic; noisy recordings shift the VAD threshold.
- **Eye-contact % too strict/lenient** — adjust `EYE_CONTACT_YAW_CONE` / `EYE_CONTACT_PITCH_CONE` in `video_analysis.py` for your camera framing.
- **LLM output too slow on Render's free tier** — cut `PREP_MAX_TOKENS`, tighten `LLM_TIMEOUT`, or switch the demo to Fast Mode.
- **Non-English or mixed-language answers** — Whisper auto-detects the language; set `WHISPER_LANG` (e.g. `en` or `ur`) to force one for a single-language test set.

---

## ⚠️ Known Limitations

- **Speaking rate depends on transcription.** `speaking_rate_wpm` divides the transcribed word count by the voiced-audio time (sum of voiced segments), so an empty or garbled transcript skews it; it still relies on the RMS-energy VAD to find voiced segments.
- **Heuristic scoring is coarser than the LLM path.** Without an API key, STAR/relevance/conciseness use keyword matching rather than LLM grading.
- **Single-speaker, front-facing assumption.** Visual analysis is tuned for one candidate mostly facing the camera; multiple faces or occlusion reduce accuracy.
- **Privacy-first staging.** Extracted audio is deleted immediately after analysis, while uploaded CVs and the staged practice video are kept for the active session (to iterate on job/company text or re-score another question) until each is cleared/replaced or expired by retention cleanup; scorecards and transcripts are deleted when the retention window expires.
- **Gemini free-tier quota is small.** Google's free tier bills per-model daily; heavy demos can hit `429`. Use a paid key, or Fast Mode for an explicitly labelled demo.
- **PDF export uses a Unicode font when available.** Without a DejaVu font, core fonts are used; scanned PDFs require OCR and are reported clearly.

---

## 🔧 Troubleshooting

| Problem | Solution |
|---|---|
| `404 NOT_FOUND` for a Gemini model | The name may be retired for your account. Set `LLM_MODEL` to a current model from Google's Models page and update `LLM_MODEL_FALLBACKS`. |
| Response takes too long | Each model is capped by `LLM_TIMEOUT`; the call budget is `LLM_TOTAL_TIMEOUT`. Reduce those values, `PREP_RETRIES`, or use Fast Mode for demos. |
| `429 RESOURCE_EXHAUSTED` from Gemini | Free-tier daily quota exhausted. Use a paid key, a different model, or Fast Mode for an explicitly labelled demo. |
| Prep guide shows "DEMO DATA - not based on your CV or the job description." | Fast Mode was enabled. Real LLM failures return `503`; no silent fallback occurs. |
| `pkg_resources` / setuptools error on install | `pip install "setuptools<82"` before installing `openai-whisper`. |
| `ffmpeg not found` | App auto-falls back to bundled `imageio-ffmpeg`; otherwise `apt-get install ffmpeg`. |
| Empty or garbled transcript | Confirm `WHISPER_MODEL` finished downloading and audio isn't silent; set `WHISPER_API_ENABLED=true`. |
| Visual metrics all return 0 | opencv/mediapipe import issue — reinstall the pinned versions (`numpy<2`) from `requirements.txt`. |
| `Report generation timed out on Render` | Render's default proxy timeout — add `--timeout 300` to the gunicorn start command. |
| Notebook `ModuleNotFoundError` | Pick the project's `venv`/`.venv` interpreter in Jupyter, not the global Python. |

---

## 🌍 Real-World Applications

- **University career services** — self-serve interview prep grounded in each student's real CV, at scale
- **Bootcamp / cohort-based programs** — objective, repeatable practice-interview feedback without a coach in every session
- **HR / L&D coaching tools** — a diagnostic layer on top of existing mock-interview programs
- **Individual job seekers** — company-specific prep without generic, one-size-fits-all question banks
- **Recruitment prep platforms / B2B Saas** — rebrandable demo generator with Fast Mode for sales demos

---

## 👨‍💻 Author

**Hamza Asif**  
BS Artificial Intelligence — DUET, Karachi

[![GitHub](https://img.shields.io/badge/GitHub-Hamza--Asif--ai-black?style=flat-square&logo=github)](https://github.com/Hamza-Asif-ai)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Hamza%20Asif-blue?style=flat-square&logo=linkedin)](https://linkedin.com/in/hamza-asif-ai)

---
