---
title: Email Classification Environment
emoji: 📧
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 8000
---

# 📧 Email Classifier AI — OpenEnv

> Meta Hackathon Phase 1 · Built with FastAPI + Python · Interactive AI Email Classification

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-green?style=flat-square)
![OpenEnv](https://img.shields.io/badge/OpenEnv-1.0-orange?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-purple?style=flat-square)

---

## 🎯 Overview

An interactive email classification **OpenEnv** environment that presents an AI agent (or a human!) with email samples and rewards correct label predictions.

- **Observation**: `{"email": "some email text..."}`  
- **Action**: `{"label": "spam" | "important" | "support"}`  
- **Reward**: `1.0` (correct) · `0.5` (close) · `0.0` (wrong)  
- **Task difficulties**: `easy`, `medium`, `hard`

---

## 🚀 Quick Start (Windows)

```batch
# Double-click run.bat (recommended)
run.bat
```

Or manually:

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Start the server
python -m uvicorn server.app:app --port 8000 --reload

# 3. Open browser
# http://localhost:8000
```

---

## 🤖 Run Inference Agent

```bash
# Demo mode — no API key needed (rule-based classifier)
python inference.py --demo

# With OpenAI (GPT)
set OPENAI_API_KEY=sk-your-key-here
python inference.py

# With HuggingFace endpoint
set HF_TOKEN=hf_your_token
set API_BASE_URL=https://your-endpoint/v1
set MODEL_NAME=mistralai/Mistral-7B-Instruct-v0.2
python inference.py
```

---

## 📡 API Reference

| Method | Endpoint        | Description |
|--------|-----------------|-------------|
| `GET`  | `/`             | Interactive web UI |
| `POST` | `/reset`        | Reset environment for a new task |
| `POST` | `/step`         | Submit a classification label |
| `GET`  | `/state`        | Current environment state |
| `GET`  | `/tasks`        | List all available tasks |
| `GET`  | `/health`       | Server health check |
| `GET`  | `/stats`        | Aggregated session statistics |
| `POST` | `/stats/reset`  | Clear session statistics |
| `GET`  | `/docs`         | Swagger UI / Interactive API docs |

---

## 📁 Project Structure

```
meta_hackathin_phase1/
├── server/
│   ├── __init__.py       # Server package
│   ├── app.py            # FastAPI application (all routes)
│   └── index.html        # Premium interactive web UI
├── environment.py        # Core reset/step/reward logic
├── models.py             # Pydantic data models
├── tasks.py              # Task definitions & registry
├── client.py             # Python SDK client
├── inference.py          # AI agent runner script
├── requirements.txt      # Python dependencies
├── pyproject.toml        # Project metadata
├── openenv.yaml          # OpenEnv spec
├── Dockerfile            # Docker container
└── run.bat               # One-click Windows launcher
```

---

## 🧪 Using the Python Client SDK

```python
from client import EmailEnvClient

client = EmailEnvClient()

# Check server health
print(client.health())  # True

# List available tasks
print(client.list_tasks())

# Run a full episode
result = client.run_episode("easy", "spam")
print(result)
# {
#   "task_id": "easy",
#   "email": "WIN A FREE iPHONE...",
#   "submitted_label": "spam",
#   "correct_label": "spam",
#   "reward": 1.0,
#   "done": True
# }
```

---

## 🐳 Docker

```bash
docker build -t email-classifier-env .
docker run -p 8000:8000 email-classifier-env
```

---

## ⚙️ Environment Variables

| Variable         | Default                   | Description |
|------------------|---------------------------|-------------|
| `OPENAI_API_KEY` | *(none)*                  | OpenAI API key for LLM inference |
| `HF_TOKEN`       | *(none)*                  | HuggingFace access token |
| `API_BASE_URL`   | `http://localhost:8000`   | Custom inference endpoint base URL |
| `MODEL_NAME`     | `gpt-3.5-turbo`           | Model to use for classification |

---

## 📊 Scoring

| Outcome  | Reward | Example |
|----------|--------|---------|
| Correct  | `1.0`  | Email is spam → agent returns `spam` |
| Close    | `0.5`  | Email is spam → agent returns `promotional` |
| Incorrect | `0.0` | Email is spam → agent returns `important` |

---

## 🛠 Tech Stack

- **Backend**: Python 3.10+, FastAPI, Uvicorn, Pydantic
- **Frontend**: Vanilla HTML/CSS/JS (glassmorphism dark UI)
- **AI Integration**: OpenAI SDK (OpenAI / HuggingFace / any compatible endpoint)
- **Container**: Docker

---

*Built for Meta Hackathon Phase 1*
