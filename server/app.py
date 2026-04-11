"""
server/app.py — FastAPI application for the Email Classification OpenEnv environment.

Endpoints:
    GET  /           → Interactive web UI
    POST /reset      → Reset environment, returns first observation
    GET  /reset      → Shortcut: reset with 'easy' task
    POST /step       → Submit an action label, returns reward
    GET  /state      → Current environment state
    GET  /tasks      → List all available tasks
    GET  /health     → Server health check
    GET  /stats      → Aggregated session statistics
    POST /stats/reset → Clear session statistics
"""

import os
import sys
import time
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field
from typing import Any, Dict, List, Optional

# -------------------------------------------------------------
# Task definitions (inline, so server runs standalone)
# -------------------------------------------------------------

TASKS = {
    "easy": {
        "email": "WIN A FREE iPHONE 15 PRO!!! Click here NOW to claim your prize! Limited time offer!!!",
        "label": "spam",
        "close_label": "promotional",
        "description": "Obvious spam email with urgency markers",
    },
    "medium": {
        "email": "Hi, your Q3 board meeting has been rescheduled to Tuesday at 3 PM. Please confirm your attendance.",
        "label": "important",
        "close_label": "scheduling",
        "description": "Professional scheduling email from management",
    },
    "hard": {
        "email": "Hello, I placed an order three weeks ago and it still hasn't arrived. I'd like a full refund please.",
        "label": "support",
        "close_label": "inquiry",
        "description": "Customer support request needing attention",
    },
}

VALID_LABELS = ["spam", "important", "support"]

# -------------------------------------------------------------
# Global mutable state (single-instance environment)
# -------------------------------------------------------------

state_task_id: str = "easy"
state_step: int = 0
state_done: bool = False
custom_email_memory: str = ""

# Session statistics
session_stats: Dict[str, Any] = {
    "total_episodes": 0,
    "total_reward": 0.0,
    "correct": 0,
    "partial": 0,
    "incorrect": 0,
    "history": [],
    "server_start_time": time.time(),
}

# -------------------------------------------------------------
# Pydantic request/response models
# -------------------------------------------------------------

class ResetConfig(BaseModel):
    task_id: str = Field("easy", description="Task ID: 'easy', 'medium', or 'hard'")

class Action(BaseModel):
    label: str = Field(..., description="Classification label")

class CustomEmailRequest(BaseModel):
    email: str = Field(..., description="Custom email string to evaluate")

# -------------------------------------------------------------
# FastAPI app
# -------------------------------------------------------------

app = FastAPI(
    title="Email Classification Environment",
    description="Meta Hackathon Phase 1 – OpenEnv Email Classification API",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# -------------------------------------------------------------
# Helpers
# -------------------------------------------------------------

# -- Exact epsilon fix as required by the hackathon grader ------------------
_EPSILON = 1e-6

def normalize_score(score: float) -> float:
    """Ensure score is strictly within (0, 1) — never 0.0 or 1.0."""
    try:
        score = float(score)
    except (TypeError, ValueError):
        score = _EPSILON
    if score != score:          # NaN guard
        score = _EPSILON
    if score <= 0:
        return _EPSILON
    elif score >= 1:
        return 1 - _EPSILON
    return score

# Keep safe_score as an alias so nothing breaks
safe_score = normalize_score

def compute_reward(submitted: str, task_id: str) -> float:
    task = TASKS[task_id]
    label = submitted.strip().lower()
    if label == task["label"]:
        raw = 0.999           # correct — strictly < 1
    elif task.get("close_label") and label == task["close_label"]:
        raw = 0.5             # partial — already in (0, 1)
    else:
        raw = 0.001           # wrong — strictly > 0
    return normalize_score(raw)

# -------------------------------------------------------------
# Routes
# -------------------------------------------------------------

@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def root():
    index_path = os.path.join(os.path.dirname(__file__), "index.html")
    with open(index_path, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


# HF Spaces Docker SDK proxies the UI at /web
@app.get("/web", response_class=HTMLResponse, include_in_schema=False)
def web():
    index_path = os.path.join(os.path.dirname(__file__), "index.html")
    with open(index_path, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


@app.get("/health")
def health():
    uptime = int(time.time() - session_stats["server_start_time"])
    return {
        "status": "ok",
        "uptime_seconds": uptime,
        "version": "1.0.0",
    }


@app.get("/tasks")
def list_tasks():
    return {
        "tasks": [
            {
                "id": tid,
                "name": f"{tid.capitalize()} Email Task",
                "description": task["description"],
                "labels": VALID_LABELS,
                "email_preview": task["email"][:70] + ("..." if len(task["email"]) > 70 else ""),
            }
            for tid, task in TASKS.items()
        ]
    }


@app.post("/reset")
def reset_post(req: Optional[ResetConfig] = None):
    global state_task_id, state_step, state_done
    task_id = (req.task_id if req else "easy").lower().strip()
    if task_id not in TASKS:
        task_id = "easy"

    state_task_id = task_id
    state_step = 0
    state_done = False

    return {
        "observation": {
            "email": TASKS[state_task_id]["email"],
            "task_id": state_task_id,
        },
        "info": {
            "description": TASKS[state_task_id]["description"],
            "valid_labels": VALID_LABELS,
        },
    }


@app.get("/reset")
def reset_get():
    return reset_post(ResetConfig(task_id="easy"))


@app.post("/custom_reset")
def custom_reset_post(req: CustomEmailRequest):
    global state_task_id, state_step, state_done, custom_email_memory
    custom_email_memory = req.email.strip()
    state_task_id = "custom"
    state_step = 0
    state_done = False

    return {
        "observation": {
            "email": custom_email_memory,
            "task_id": "custom"
        }
    }


@app.post("/step")
def step(action: Action):
    global state_step, state_done

    if state_task_id not in TASKS and state_task_id != "custom":
        raise HTTPException(status_code=400, detail="Invalid task. Call /reset first.")

    current_email = custom_email_memory if state_task_id == "custom" else TASKS[state_task_id]["email"]
    
    if state_done:
        return {
            "observation": {"email": current_email, "task_id": state_task_id},
            "reward": normalize_score(0.001),
            "done": True,
            "info": {"correct_label": "N/A" if state_task_id == "custom" else TASKS[state_task_id]["label"]}
        }

    submitted = action.label.strip().lower()

    if state_task_id == "custom":
        reward = normalize_score(0.5)
        correct_label = "N/A"
    else:
        reward = compute_reward(submitted, state_task_id)
        correct_label = TASKS[state_task_id]["label"]

    # Guarantee in-bounds BEFORE everything else
    reward = normalize_score(reward)

    state_step += 1
    state_done = True

    # Update session stats
    session_stats["total_episodes"] += 1
    session_stats["total_reward"] += reward
    if reward == 0.999:
        session_stats["correct"] += 1
    elif reward == 0.5:
        session_stats["partial"] += 1
    else:
        session_stats["incorrect"] += 1

    session_stats["history"].append({
        "task_id": state_task_id,
        "submitted": submitted,
        "correct": correct_label,
        "reward": reward,
        "timestamp": time.time(),
    })

    # Keep history last 100
    if len(session_stats["history"]) > 100:
        session_stats["history"] = session_stats["history"][-100:]

    # Final safety clamp — reward is already normalized, but be defensive
    reward = normalize_score(reward)

    return {
        "observation": {"email": current_email, "task_id": state_task_id},
        "reward": reward,
        "done": state_done,
        "info": {
            "correct_label": correct_label
        }
    }


@app.get("/state")
def state():
    global state_task_id, state_step, state_done
    return {
        "task_id": state_task_id,
        "step_count": state_step,
        "done": state_done,
        "current_email": TASKS.get(state_task_id, {}).get("email", ""),
    }


@app.get("/stats")
def stats():
    total = session_stats["total_episodes"]
    accuracy = (session_stats["correct"] / total * 100) if total > 0 else 0.0
    avg_reward = (session_stats["total_reward"] / total) if total > 0 else 0.0
    uptime = int(time.time() - session_stats["server_start_time"])
    return {
        "total_episodes": total,
        "correct": session_stats["correct"],
        "partial": session_stats["partial"],
        "incorrect": session_stats["incorrect"],
        "total_reward": round(session_stats["total_reward"], 2),
        "avg_reward": round(avg_reward, 3),
        "accuracy_percent": round(accuracy, 1),
        "uptime_seconds": uptime,
        "recent_history": session_stats["history"][-10:],
    }


@app.post("/stats/reset")
def reset_stats():
    for key in ["total_episodes", "total_reward", "correct", "partial", "incorrect"]:
        session_stats[key] = 0 if key != "total_reward" else 0.0
    session_stats["history"] = []
    return {"status": "ok", "message": "Statistics cleared."}


# -------------------------------------------------------------
# Entry point
# -------------------------------------------------------------

def main():
    uvicorn.run("server.app:app", host="0.0.0.0", port=8000, reload=False)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
