"""Task 2: caller-gender detection (rules + Naive Bayes; no transformer models)."""
from .detector import GenderResult, Weights, detect
from .names import name_gender
from .roles import RoleNB

__all__ = ["detect", "Weights", "GenderResult", "RoleNB", "name_gender"]
