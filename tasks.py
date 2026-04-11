"""
Task definitions for the Email Classification OpenEnv environment.
Provides a rich set of labeled email samples across difficulty levels.
"""
from typing import Dict, List
from models import TaskDefinition


# ─────────────────────────────────────────────────────────────
# TASK REGISTRY
# Each key corresponds to a task_id used in /reset
# ─────────────────────────────────────────────────────────────

TASK_REGISTRY: Dict[str, TaskDefinition] = {
    # ── Easy Task: obvious spam ──────────────────────────────
    "easy": TaskDefinition(
        email="WIN A FREE iPHONE 15 PRO!!! Click here NOW to claim your prize! Limited time offer!!!",
        label="spam",
        close_label="promotional",
        description="Obvious promotional spam with excessive punctuation and urgency",
    ),

    # ── Medium Task: important professional email ─────────────
    "medium": TaskDefinition(
        email="Hi, your Q3 board meeting has been rescheduled to Tuesday at 3 PM. Please confirm your attendance.",
        label="important",
        close_label="scheduling",
        description="Professional internal scheduling message",
    ),

    # ── Hard Task: customer support request ──────────────────
    "hard": TaskDefinition(
        email="Hello, I placed an order three weeks ago and it still hasn't arrived. I'd like a full refund please.",
        label="support",
        close_label="inquiry",
        description="Customer service request requiring action",
    ),
}

# Full task list returned by /tasks endpoint
TASK_LIST: List[Dict] = [
    {
        "id": task_id,
        "name": f"{task_id.capitalize()} Email Task",
        "description": task.description,
        "email_preview": task.email[:60] + "..." if len(task.email) > 60 else task.email,
        "labels": ["spam", "important", "support"],
    }
    for task_id, task in TASK_REGISTRY.items()
]


def get_task(task_id: str) -> TaskDefinition:
    """Retrieve a task definition by ID, defaulting to 'easy'."""
    return TASK_REGISTRY.get(task_id, TASK_REGISTRY["easy"])


def list_task_ids() -> List[str]:
    """Return all valid task IDs."""
    return list(TASK_REGISTRY.keys())
