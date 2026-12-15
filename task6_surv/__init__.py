"""Finite binary-outcome information decomposition and task-aware prediction."""

from .pid import PID, pid, soft_pid
from .stability import EncodingAudit, encoding_audit
from .evidence import Evidence, additive_evidence, additive_nll
from .overlay import InteractionOverlay, OverlayFit, rectangle_loss
from .guard import GateFit, GuardedOverlay
from .path_value import (
    PathBounds,
    PathEvidence,
    path_gain_bounds,
    mix_path_hazards,
    fit_path_weight,
    path_gain_evidence,
)
from .correction import correct, apply_correction, Correction
from .model import Task6Head, Codes, Prediction
from .atoms import (
    FiniteAtomHead,
    SplitPID,
    AtomObjective,
    AtomGrid,
    split_pid,
    atom_grid,
)
from .missing import InteractionRange, missing_interaction, confidence_interaction
from .decision import CompletionGame, MarginFit, RobustFit
from .directional import DirectionalFit, DirectionalPolicy
from .graph import SupportAtomHead, SupportGrid, SupportTarget, SupportObjective
from .calibrate import (
    CalibratedPath,
    CalibratedTable,
    calibrate_binary_counts,
    calibrate_path_weight,
)
from .cycles import CycleFit, CycleThreshold, cycle_threshold, fit_cycle_policy
from .floor import InteractionFloor, interaction_floor, interval_additive_loss
from .conditional import (
    ConditionalEvidence,
    conditional_evidence,
    conditional_loss,
    fit_conditional,
)
from .objectives import retention_loss
from .inputs import (
    Alignment,
    ObservedCounts,
    alignment_loss,
    observed_counts,
    soft_counts,
)
from .objectives import (
    main_loss,
    interaction_loss,
    MainLoss,
    InteractionLoss,
    stratified_synergy,
)

__all__ = [
    "PID",
    "Alignment",
    "ObservedCounts",
    "alignment_loss",
    "observed_counts",
    "soft_counts",
    "EncodingAudit",
    "encoding_audit",
    "Evidence",
    "additive_evidence",
    "additive_nll",
    "InteractionOverlay",
    "GuardedOverlay",
    "GateFit",
    "PathBounds",
    "PathEvidence",
    "CalibratedPath",
    "CalibratedTable",
    "calibrate_binary_counts",
    "calibrate_path_weight",
    "CycleFit",
    "CycleThreshold",
    "cycle_threshold",
    "fit_cycle_policy",
    "InteractionFloor",
    "interaction_floor",
    "interval_additive_loss",
    "path_gain_bounds",
    "mix_path_hazards",
    "fit_path_weight",
    "path_gain_evidence",
    "OverlayFit",
    "rectangle_loss",
    "retention_loss",
    "pid",
    "soft_pid",
    "Task6Head",
    "FiniteAtomHead",
    "SupportAtomHead",
    "SupportGrid",
    "SupportTarget",
    "SupportObjective",
    "SplitPID",
    "AtomObjective",
    "AtomGrid",
    "split_pid",
    "atom_grid",
    "InteractionRange",
    "CompletionGame",
    "DirectionalPolicy",
    "DirectionalFit",
    "MarginFit",
    "RobustFit",
    "ConditionalEvidence",
    "conditional_evidence",
    "conditional_loss",
    "fit_conditional",
    "missing_interaction",
    "confidence_interaction",
    "Codes",
    "Prediction",
    "correct",
    "apply_correction",
    "Correction",
    "main_loss",
    "interaction_loss",
    "MainLoss",
    "InteractionLoss",
    "stratified_synergy",
]
