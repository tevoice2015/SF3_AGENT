from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Literal

# Basic geometry -----------------------------------------------------------------


@dataclass(slots=True)
class BBox:
    x1: float
    y1: float
    x2: float
    y2: float

    def w(self) -> float:
        return max(0.0, self.x2 - self.x1)

    def h(self) -> float:
        return max(0.0, self.y2 - self.y1)

    def cx(self) -> float:
        return (self.x1 + self.x2) * 0.5

    def cy(self) -> float:
        return (self.y1 + self.y2) * 0.5

    def area(self) -> float:
        return self.w() * self.h()


# Detection lite -----------------------------------------------------------------


@dataclass(slots=True)
class DetectionLite:
    bbox: BBox
    conf: float = 1.0
    label: str = "fighter"


# Config -------------------------------------------------------------------------


@dataclass(slots=True)
class IdentityV3Weights:
    alpha_motion: float = 0.40
    beta_appearance: float = 0.45
    gamma_geometry: float = 0.10
    delta_sideprior: float = 0.05


@dataclass(slots=True)
class IdentityV3KalmanCfg:
    process_var: float = 6.0
    meas_var: float = 18.0
    alpha: float = 0.85
    beta: float = 0.40


@dataclass(slots=True)
class IdentityV3AppearanceCfg:
    space: str = "HSV"
    roi: str = "upper_torso"
    hist_bins: int = 16
    ema_tau: float = 8.0
    min_area_px: int = 2500
    missing_appearance_beta: float = 0.18


@dataclass(slots=True)
class IdentityV3PenaltiesCfg:
    lambda_switch_base: float = 0.65
    lambda_switch_crossup: float = 0.18
    small_margin_cooldown: int = 4  # frames


@dataclass(slots=True)
class IdentityV3PriorsCfg:
    side_frames: int = 12
    side_strength0_1: float = 0.05


@dataclass(slots=True)
class IdentityV3FreezeCfg:
    iou_keep: float = 0.50
    max_frames: int = 3


@dataclass(slots=True)
class IdentityV3Config:
    window: int = 10
    weights: IdentityV3Weights = field(default_factory=IdentityV3Weights)
    kalman: IdentityV3KalmanCfg = field(default_factory=IdentityV3KalmanCfg)
    appearance: IdentityV3AppearanceCfg = field(default_factory=IdentityV3AppearanceCfg)
    penalties: IdentityV3PenaltiesCfg = field(default_factory=IdentityV3PenaltiesCfg)
    priors: IdentityV3PriorsCfg = field(default_factory=IdentityV3PriorsCfg)
    freeze: IdentityV3FreezeCfg = field(default_factory=IdentityV3FreezeCfg)


# State/trace --------------------------------------------------------------------


@dataclass(slots=True)
class IdentityTrace:
    frame_idx: int
    E0: float
    E1: float
    margin: float
    lambda_used: float
    crossup_detected: bool
    sideprior_active: bool
    freeze_active: bool
    degrade_applied: bool
    decision: Literal["keep", "swap", "freeze_keep"]


@dataclass(slots=True)
class IdentityDecision:
    assign: Dict[str, DetectionLite]  # keys: "P1", "P2"
    trace: IdentityTrace


# Internal states ----------------------------------------------------------------


@dataclass(slots=True)
class ABFilterState:
    cx: float = 0.0
    cy: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    w: float = 0.0
    h: float = 0.0
    init: bool = False


@dataclass(slots=True)
class AppearanceModel:
    hist: Optional[List[float]] = None
    decay: float = 0.8


@dataclass(slots=True)
class IdentityBuffers:
    filt_P1: ABFilterState = field(default_factory=ABFilterState)
    filt_P2: ABFilterState = field(default_factory=ABFilterState)
    app_P1: AppearanceModel = field(default_factory=AppearanceModel)
    app_P2: AppearanceModel = field(default_factory=AppearanceModel)
    last_state: int = 0
    freeze_left: int = 0
    sideprior_frames_left: int = 0
