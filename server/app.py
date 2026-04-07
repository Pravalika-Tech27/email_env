import uvicorn  # type: ignore
from fastapi import FastAPI  # type: ignore
from pydantic import BaseModel  # type: ignore
from typing import Dict, Any, Optional

app = FastAPI()

@app.get("/")
def root():
    return {"status": "ok", "message": "Email Classification OpenEnv Running"}

class Observation(BaseModel):
    email: str

class Action(BaseModel):
    label: str

TASKS = {
    "easy": {"email": "Win a free iPhone now!!!", "label": "spam", "close_label": "promotional"},
    "medium": {"email": "Meeting scheduled at 3 PM", "label": "important", "close_label": "scheduling"},
    "hard": {"email": "I need help with my order and refund", "label": "support", "close_label": "inquiry"},
}

state_task_id: str = "easy"
state_step: int = 0
state_done: bool = False

class ResetConfig(BaseModel):
    task_id: str = "easy"

@app.post("/reset")
def reset_post(req: Optional[ResetConfig] = None):
    global state_task_id, state_step, state_done
    task_id = req.task_id if req else "easy"
    if task_id not in TASKS:
        task_id = "easy"
        
    state_task_id = task_id
    state_step = 0
    state_done = False
    
    return {
        "observation": {"email": TASKS[state_task_id]["email"]},
        "info": {}
    }

@app.get("/reset")
def reset_get():
    return reset_post(ResetConfig(task_id="easy"))  # type: ignore

@app.post("/step")
def step(action: Action):
    global state_step, state_done
    
    if state_done:
        return {
            "observation": {"email": TASKS[state_task_id]["email"]},
            "reward": 0.0,
            "done": True,
            "info": {"error": "Episode finished"}
        }
    
    action_label = action.label.lower().strip()
    correct = TASKS[state_task_id]["label"]
    close = TASKS[state_task_id].get("close_label", "")
    
    if action_label == correct:
        reward = 1.0
    elif action_label == close:
        reward = 0.5
    else:
        reward = 0.0
    
    state_step += 1  # type: ignore
    state_done = True
    
    return {
        "observation": {"email": TASKS[state_task_id]["email"]},
        "reward": float(reward),
        "done": state_done,
        "info": {"correct_label": correct}
    }

@app.get("/state")
def state():
    return {
        "task_id": state_task_id,
        "step_count": state_step,
        "done": state_done
    }

def main():
    uvicorn.run(app, host="0.0.0.0", port=8000)

if __name__ == "__main__":
    main()
