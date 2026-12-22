"""
stratos/experiments/__init__.py
Experiment runner and evaluation utilities for STRATOS Phase 4.2.
"""

from .experiment_runner import EvaluationSummary, ExperimentRunner, compute_metrics

__all__ = [
    "ExperimentRunner",
    "EvaluationSummary",
    "compute_metrics",
]
