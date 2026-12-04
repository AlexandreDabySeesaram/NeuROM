"""Training strategies for tensor decompositions."""

from neurom.training.history import StageRecord, TrainingHistory
from neurom.training.criteria import (
    PhaseCriterion,
    StageCriterion,
    Stagnation,
    FixedIterations,
    GradientNorm,
    MinIterations,
    Watch,
    RelativeGain,
    Usefulness,
    MaxStages,
    AnyOf,
)
from neurom.training.progress import ProgressReporter, ProgressLog
from neurom.training.base import Phase, PGDTrainer
from neurom.training.greedy import GreedyTrainer
from neurom.training.simultaneous import SimultaneousTrainer

__all__ = [
    "StageRecord",
    "TrainingHistory",
    "PhaseCriterion",
    "StageCriterion",
    "Stagnation",
    "FixedIterations",
    "GradientNorm",
    "MinIterations",
    "Watch",
    "RelativeGain",
    "Usefulness",
    "MaxStages",
    "AnyOf",
    "Phase",
    "PGDTrainer",
    "GreedyTrainer",
    "SimultaneousTrainer",
    "ProgressReporter",
    "ProgressLog",
]
