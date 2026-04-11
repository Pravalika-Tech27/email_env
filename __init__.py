"""
Email Classification OpenEnv - Package root.
"""
from environment import EmailClassificationEnvironment
from models import Observation, Action, ResetConfig, StepResult, TaskDefinition
from tasks import TASK_REGISTRY, get_task, list_task_ids

__all__ = [
    "EmailClassificationEnvironment",
    "Observation",
    "Action",
    "ResetConfig",
    "StepResult",
    "TaskDefinition",
    "TASK_REGISTRY",
    "get_task",
    "list_task_ids",
]

__version__ = "1.0.0"
__author__ = "Meta Hackathon Phase 1"
