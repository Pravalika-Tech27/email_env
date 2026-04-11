"""
Environment core logic for the Email Classification OpenEnv system.

The Environment class wraps state management and reward computation,
following the standard reset() / step() interface pattern.
"""
from typing import Any, Dict, Tuple
from models import TaskDefinition
from tasks import TASK_REGISTRY, get_task

# -------------------------------------------------------------
# Exact epsilon fix as required by the hackathon grader
# -------------------------------------------------------------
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

# alias for compatibility
safe_score = normalize_score


# Valid classification labels
VALID_LABELS = frozenset(["spam", "important", "support"])


class EmailClassificationEnvironment:
    """
    A stateful environment that presents email samples and scores
    AI agent classifications using a reward signal.

    Reward schema (strictly within (0, 1) exclusive):
        0.999 — exact match with the correct label
        0.5   — partial match (close_label)
        0.001 — incorrect classification
    """

    def __init__(self) -> None:
        self._task_id: str = "easy"
        self._task: TaskDefinition = TASK_REGISTRY["easy"]
        self._step_count: int = 0
        self._done: bool = False

    # -----------------------------------------
    # Public API
    # -----------------------------------------

    def reset(self, task_id: str = "easy") -> Dict[str, Any]:
        """
        Reset the environment for a new episode.

        Returns the initial observation dict.
        """
        if task_id not in TASK_REGISTRY:
            task_id = "easy"

        self._task_id = task_id
        self._task = get_task(task_id)
        self._step_count = 0
        self._done = False

        return {
            "observation": {"email": self._task.email, "task_id": self._task_id},
            "info": {"task_description": self._task.description},
        }

    def step(self, label: str) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        """
        Apply an action (label) to the current environment state.

        Returns: (observation, reward, done, info)
        """
        if self._done:
            return (
                {"email": self._task.email, "task_id": self._task_id},
                normalize_score(0.001),
                True,
                {"correct_label": self._task.label},
            )

        label = label.strip().lower()
        reward = self._compute_reward(label)

        self._step_count += 1
        self._done = True

        info = {
            "correct_label": self._task.label
        }

        reward = normalize_score(reward)

        return (
            {"email": self._task.email, "task_id": self._task_id},
            reward,
            self._done,
            info,
        )

    @property
    def state(self) -> Dict[str, Any]:
        """Return the current internal state snapshot."""
        return {
            "task_id": self._task_id,
            "step_count": self._step_count,
            "done": self._done,
        }

    # -----------------------------------------
    # Private helpers
    # -----------------------------------------

    def _compute_reward(self, label: str) -> float:
        """Compute and return the reward for the submitted label."""
        correct = self._task.label.lower()
        close = (self._task.close_label or "").lower()

        if label == correct:
            score = 0.999
        elif close and label == close:
            score = 0.5
        else:
            score = 0.001
            
        return normalize_score(score)

