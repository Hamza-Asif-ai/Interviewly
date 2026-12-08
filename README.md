# 🎤 Interviewly: AI Interview Buddy & Performance Analyzer

Interviewly generates a CV-based interview prep guide using RAG, then scores a recorded practice answer on **Content**, **Speech** and **Visual** delivery.

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?logo=fastapi)
![Gradio](https://img.shields.io/badge/UI-Gradio-FF7C00?logo=gradio)
![Whisper](https://img.shields.io/badge/Speech-faster--whisper-412991)
![MediaPipe](https://img.shields.io/badge/Vision-MediaPipe%20%2B%20OpenCV-00A67E)
![ChromaDB](https://img.shields.io/badge/RAG-ChromaDB-6E56CF)

> **Status:** runs locally. There is no hosted live demo.

## ✨ Features

### Prep Engine
Upload a CV (PDF, DOCX or TXT), a job description and a company overview to get:
- 5 technical and 3 behavioral questions with short STAR answers
- 5 company-specific positioning tips
- 5 skill-gap items
- PDF export

The prompt and validation steps are designed to keep answers grounded in the CV. LLM output can still be wrong, so review it before use.

### Practice Engine
Upload or record a practice answer to get a scorecard:

| Dimension | Weight | Signals |
|---|---|---|
| Content | 40% | STAR structure, relevance, conciseness, filler words |
| Speech | 30% | Speaking rate, pauses, pitch variation, clarity |
| Visual | 30% | Face detection, camera-facing %, posture, head movement |

It also returns strengths, weaknesses and improvement tips.

### Fast Mode
An optional toggle that shows **pre-saved demo data** without running the LLM, Whisper or MediaPipe. Outputs are labelled `DEMO DATA`.

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| API / UI | FastAPI, Gradio |
| LLM | Gemini via OpenAI-compatible endpoint, with model fallbacks |
| Speech-to-text | faster-whisper (CPU, int8, `base` by default) |
| Vision | MediaPipe Holistic, OpenCV `solvePnP` |
| Audio | librosa, soundfile |
| RAG | ChromaDB, Sentence-Transformers (`all-MiniLM-L6-v2`) |
| Storage | SQLite, SQLAlchemy |
| Documents | pdfplumber, PyPDF2, python-docx, fpdf2 |

## 🔄 Practice Pipeline

```
Video → ffmpeg (16 kHz mono audio)
      → faster-whisper transcription (non-English is translated by the LLM)
      → text, audio (librosa) and video (MediaPipe) analysis
      → weighted scorecard → LLM review → SQLite
```

The REST API runs the three analyses concurrently. The Gradio UI runs the extraction steps sequentially.

## 🚀 Run Locally

Requires Python 3.11.

```bash
git clone https://github.com/Hamza-Asif-ai/Interviewly.git
cd Interviewly
python -m venv venv
venv\Scripts\activate        # macOS/Linux: source venv/bin/activate
pip install --upgrade pip "setuptools<82" wheel
pip install -r requirements.txt
copy .env.example .env       # macOS/Linux: cp .env.example .env
python run.py
```

Add your Gemini key to `OPENAI_API_KEY` in `.env`, then open http://localhost:7860.

Model files are downloaded on first use, so the first run needs internet and takes longer.

Without an API key, real Prep generation is unavailable and Practice uses heuristic scoring.

### Docker

```bash
cp .env.example .env
docker-compose up --build
```

Set `GRADIO_SERVER_NAME=0.0.0.0` where the server is started with `python run.py` inside a container. The provided Dockerfile already binds gunicorn to `0.0.0.0:7860`.

## 🔌 API

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Health check |
| `/prep/generate` | POST | Generate a prep guide |
| `/prep/{guide_id}` | GET | Fetch a guide |
| `/practice/upload` | POST | Analyze a practice video |
| `/practice/{video_id}/report` | GET | Fetch a report (needs `X-Access-Token`) |

## ⚙️ Configuration

See `.env.example` for all settings.

| Variable | Default | Purpose |
|---|---|---|
| `WHISPER_MODEL` | `base` | `tiny`, `base` or `small` |
| `WHISPER_LANG` | auto | Force `en` or `ur` |
| `LLM_TIMEOUT` | `30` | Per-model timeout (seconds) |
| `LLM_TOTAL_TIMEOUT` | `60` | Total LLM budget (seconds) |
| `PIPELINE_STEP_TIMEOUT` | `60` | Limit per processing step |
| `MAX_UPLOAD_MB` | `50` | Upload size limit |
| `RETENTION_HOURS` | `168` | Data retention window |

## 🔒 Privacy

- The REST API deletes uploaded video and audio after processing.
- The Gradio UI may keep the staged video for re-scoring until it is cleared, replaced or expired.
- CV text, pasted text and transcripts are sent to the configured LLM provider.

## 🧪 Tests

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

## ⚠️ Known Limitations

- "Eye contact" is estimated from **head pose**, not eye gaze.
- Video is sampled at about 0.5–2 frames per second.
- Visual analysis assumes one front-facing person.
- Transcription errors affect speaking rate and content scores.
- Scores are heuristic and LLM-based and have not been validated against human interviewers.
- The hosted Whisper API fallback needs a provider that supports `whisper-1`; do not rely on it with the default Gemini endpoint.
- Hosting needs enough memory for the speech, vision and embedding models; 512 MB instances are unlikely to be sufficient.

## 👨‍💻 Author

**Hamza Asif**, BS Artificial Intelligence, DUET Karachi

[GitHub](https://github.com/Hamza-Asif-ai) · [LinkedIn](https://linkedin.com/in/hamzaasif-ai)
