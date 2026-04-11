"""
Pydantic models for the Email Classification OpenEnv environment.
"""
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any


class Observation(BaseModel):
    """The observation returned to the agent after a reset or step."""
    email: str = Field(..., description="The email text to classify")
    task_id: Optional[str] = Field(None, description="Current task identifier")


class Action(BaseModel):
    """The action submitted by the agent."""
    label: str = Field(..., description="Classification label: 'spam', 'important', or 'support'")


class ResetConfig(BaseModel):
    """Configuration for resetting the environment."""
    task_id: str = Field("easy", description="Task difficulty: 'easy', 'medium', or 'hard'")


class StepResult(BaseModel):
    """Result returned after submitting an action."""
    observation: Dict[str, Any] = Field(..., description="Current observation")
    reward: float = Field(..., description="Reward signal (0.001, 0.5, or 0.999)")
    done: bool = Field(..., description="Whether the episode has ended")
    info: Dict[str, Any] = Field(default_factory=dict, description="Additional info")


class ResetResult(BaseModel):
    """Result returned after resetting the environment."""
    observation: Dict[str, Any] = Field(..., description="Initial observation")
    info: Dict[str, Any] = Field(default_factory=dict)


class EnvironmentState(BaseModel):
    """Current internal state of the environment."""
    task_id: str
    step_count: int
    done: bool


class TaskDefinition(BaseModel):
    """Defines a single classification task."""
    email: str
    label: str  # correct label
    close_label: Optional[str] = None  # partial credit label
    description: Optional[str] = None


class ScoreReport(BaseModel):
    """Aggregated score report from a full inference run."""
    total_tasks: int
    correct: int
    partial: int
    incorrect: int
    total_reward: float
    accuracy: float
    results: list = Field(default_factory=list)
