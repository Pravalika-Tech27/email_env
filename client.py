"""
client.py — Python client SDK for the Email Classification Environment.

Usage:
    from client import EmailEnvClient

    client = EmailEnvClient()                   # defaults to localhost:8000
    obs = client.reset("easy")
    result = client.step("spam")
    print(result)
"""
import requests
from typing import Any, Dict, Optional


class EmailEnvClient:
    """
    A lightweight HTTP client for interacting with the Email Classification
    FastAPI environment server.

    Wraps /reset, /step, /state, and /tasks endpoints.
    """

    def __init__(self, base_url: str = "http://localhost:8000", timeout: int = 10) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._session = requests.Session()
        self._session.headers.update({"Content-Type": "application/json"})

    # -----------------------------------------
    # Core API
    # -----------------------------------------

    def reset(self, task_id: str = "easy") -> Dict[str, Any]:
        """
        Reset the environment with the specified task.

        Args:
            task_id: One of 'easy', 'medium', 'hard'

        Returns:
            dict with 'observation' and 'info' keys
        """
        resp = self._session.post(
            f"{self.base_url}/reset",
            json={"task_id": task_id},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()

    def step(self, label: str) -> Dict[str, Any]:
        """
        Submit a classification label to the environment.

        Args:
            label: One of 'spam', 'important', 'support'

        Returns:
            dict with 'observation', 'reward', 'done', and 'info' keys
        """
        resp = self._session.post(
            f"{self.base_url}/step",
            json={"label": label},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()

    def get_state(self) -> Dict[str, Any]:
        """Return the current environment state."""
        resp = self._session.get(f"{self.base_url}/state", timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def list_tasks(self) -> Dict[str, Any]:
        """Return available task definitions."""
        resp = self._session.get(f"{self.base_url}/tasks", timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def health(self) -> bool:
        """Return True if the server is reachable."""
        try:
            resp = self._session.get(f"{self.base_url}/health", timeout=self.timeout)
            return resp.ok
        except requests.RequestException:
            return False

    # -------------------------------------------------------------
# Convenience methods
# -------------------------------------------------------------

    def run_episode(self, task_id: str, label: str) -> Dict[str, Any]:
        """
        Run a full single episode: reset -> step -> return result.

        Returns:
            dict with email, submitted_label, correct_label, reward
        """
        obs_data = self.reset(task_id)
        email = obs_data.get("observation", {}).get("email", "")

        result = self.step(label)
        info = result.get("info", {})

        return {
            "task_id": task_id,
            "email": email,
            "submitted_label": label,
            "correct_label": info.get("correct_label", "unknown"),
            "reward": result.get("reward", 0.001),
            "done": result.get("done", True),
        }


    def __repr__(self) -> str:
        return f"EmailEnvClient(base_url='{self.base_url}')"
