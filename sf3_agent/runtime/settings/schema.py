from typing import Literal, Optional, Tuple, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class DeviceCfg(BaseModel):
    use_cuda: bool = True
    cuda_device: int = 0


class SeedCfg(BaseModel):
    global_seed: int = 123
    torch_deterministic: bool = True


class VideoCfg(BaseModel):
    source: Literal["window", "screen", "file"] = "window"
    target_window_title: str = "Street Fighter III 3rd Strike"
    fps_target: int = 60
    width: int = 384
    height: int = 224


class DetectorCfg(BaseModel):
    backend: Literal["mock", "yolov8", "torch", "tensorrt"] = "yolov8"
    weights: Optional[str] = None
    imgsz: int = 384
    conf: float = 0.35
    iou: float = 0.45
    max_det: int = 64
    classes: Optional[list[int]] = None
    device: Optional[Union[str, int]] = None
    trt_workspace_gb: int = 1
    # Campos legacy para compatibilidad hacia atras
    model_path: Optional[str] = None
    img_size: Optional[int] = None
    conf_thr: Optional[float] = None
    iou_thr: Optional[float] = None

    model_config = ConfigDict(extra="ignore")

    @model_validator(mode="after")
    def _migrate_legacy_fields(self) -> "DetectorCfg":
        if self.weights is None and self.model_path:
            object.__setattr__(self, "weights", self.model_path)
        if self.img_size is not None:
            object.__setattr__(self, "imgsz", self.img_size)
        if self.conf_thr is not None:
            object.__setattr__(self, "conf", self.conf_thr)
        if self.iou_thr is not None:
            object.__setattr__(self, "iou", self.iou_thr)
        return self


class TrackerCfg(BaseModel):
    algo: Literal["identity", "bytetrack_like", "mock"] = "identity"
    max_age: int = 10
    match_iou_thr: float = 0.3


class HUDRange(BaseModel):
    lo: Tuple[int, int, int]
    hi: Tuple[int, int, int]


class HUDCfg(BaseModel):
    mode: Literal["ocr", "template", "mock"] = "template"
    expect_timer_fps: int = 60
    portrait_p1: Tuple[int, int, int, int] = (5, 42, 34, 45)
    portrait_p2: Tuple[int, int, int, int] = (348, 42, 377, 45)
    roi_hp_p1: Tuple[int, int, int, int] = (8, 17, 168, 22)
    roi_hp_p2: Tuple[int, int, int, int] = (216, 17, 376, 22)
    roi_meter_p1: Tuple[int, int, int, int] = (47, 212, 160, 215)
    roi_meter_p2: Tuple[int, int, int, int] = (223, 212, 335, 215)
    roi_meter_digit_p1: Tuple[int, int, int, int] = (22, 202, 32, 215)
    roi_meter_digit_p2: Tuple[int, int, int, int] = (350, 202, 361, 215)
    hsv_meter_ranges: Tuple[Tuple[Tuple[int, int, int], Tuple[int, int, int]], ...] = (
        ((82, 70, 100), (110, 255, 255)),
    )
    thresh_meter_fraction: float = 0.15


class PolicyCfg(BaseModel):
    kind: Literal["scripted", "scripted_baseline", "simple_fighter", "ml"] = "scripted"
    catalog_name: Optional[str] = None
    device: Literal["cpu", "cuda"] = "cuda"


class SchedulerCfg(BaseModel):
    k_delay_frames: int = 2
    pulse_ms_min_btn: int = 20
    pulse_ms_min_dir: int = 30
    gap_ms_dir: int = 12
    gap_ms_btn: int = 12


class InputCfg(BaseModel):
    backend: Literal["win32", "dxvk", "mock"] = "win32"
    rate_limit_cmds_per_sec: int = 120


class ProjectileDefenseCfg(BaseModel):
    enabled: bool = True
    hazard_fast_px: int = 48
    hazard_mid_px: int = 80
    hazard_slow_px: int = 96
    hazard_mid_px: int = 80
    low_band_min: float = 0.55
    low_band_max: float = 0.95
    band_pad_fast: float = 0.10
    prefer: Literal["block_first", "parry_first", "evade_first"] = "block_first"
    allow_parry: bool = True
    allow_evade: bool = True
    corner_near_px: int = 64
    use_velocity: bool = True
    ewma_alpha: float = 0.6
    pre_margin_frames: int = 3
    post_margin_frames: int = 1
    max_parry_taps: int = 2
    block_hold_frames: int = 8
    parry_tap_frames: int = 2

    model_config = ConfigDict(extra="ignore")

    @field_validator("hazard_fast_px")
    @classmethod
    def _hazard_fast_px_positive(cls, v: int) -> int:
        assert v >= 0, "hazard_fast_px debe ser >= 0"
        return v

    @field_validator("hazard_mid_px")
    @classmethod
    def _hazard_mid_px_positive(cls, v: int) -> int:
        assert v >= 0, "hazard_mid_px debe ser >= 0"
        return v

    @field_validator("hazard_slow_px")
    @classmethod
    def _hazard_slow_px_positive(cls, v: int) -> int:
        assert v >= 0, "hazard_slow_px debe ser >= 0"
        return v

    @model_validator(mode="after")
    def _check_hazard_order(self) -> "ProjectileDefenseCfg":
        assert (
            self.hazard_fast_px <= self.hazard_mid_px <= self.hazard_slow_px
        ), "Se requiere hazard_fast_px <= hazard_mid_px <= hazard_slow_px"
        return self

    @model_validator(mode="after")
    def _check_low_band(self) -> "ProjectileDefenseCfg":
        assert (
            0.0 < self.low_band_min < self.low_band_max < 1.0
        ), "low_band_min y low_band_max deben cumplir 0 < min < max < 1"
        return self

    @field_validator("band_pad_fast")
    @classmethod
    def _band_pad_non_negative(cls, v: float) -> float:
        assert v >= 0.0, "band_pad_fast debe ser >= 0"
        return v

    @field_validator("ewma_alpha")
    @classmethod
    def _alpha_bounds(cls, v: float) -> float:
        assert 0.0 < v <= 1.0, "ewma_alpha debe estar en (0, 1]"
        return v

    @field_validator("pre_margin_frames", "post_margin_frames", "max_parry_taps")
    @classmethod
    def _non_negative_int(cls, v: int) -> int:
        assert v >= 0, "La configuración debe ser >= 0"
        return v

    @field_validator("block_hold_frames", "parry_tap_frames")
    @classmethod
    def _positive_frames(cls, v: int) -> int:
        assert v > 0, "Los cuadros deben ser > 0"
        return v


class DefenseManagerCfg(BaseModel):
    enabled: bool = True
    projectile: ProjectileDefenseCfg = Field(default_factory=ProjectileDefenseCfg)
    defense_only: bool = False

    model_config = ConfigDict(extra="ignore")


class OverlayCfg(BaseModel):
    show_bboxes: bool = True
    show_tracks: bool = True
    show_hud: bool = True
    show_fps: bool = True
    show_latency: bool = True
    show_inputs: bool = False


class RendererCfg(BaseModel):
    enabled: bool = False
    mode: Literal["debug", "none"] = "debug"
    window_title: str = "SF3 Agent Overlay"
    overlay: OverlayCfg = OverlayCfg()


class TelemetryPerfCfg(BaseModel):
    stage_times: bool = True


class TelemetryCfg(BaseModel):
    enabled: bool = True
    log_each_n_frames: int = 60
    perf: TelemetryPerfCfg = Field(default_factory=TelemetryPerfCfg)


class RecorderCfg(BaseModel):
    enabled: bool = False
    out_dir: str = "runs/episodes"
    format: Literal["jsonl", "parquet"] = "jsonl"


class PathsCfg(BaseModel):
    models_dir: str = "models/"
    data_dir: str = "data/"
    logs_dir: str = "runs/logs"
    pipeline_log_path: Optional[str] = None


class IdentityCfg(BaseModel):
    assoc_alpha: float = 0.55
    assoc_beta: float = 0.35
    assoc_gamma: float = 0.1
    freeze_iou: float = 0.65
    freeze_frames: int = 6
    cooldown_frames: int = 12
    flip_guard_frames: int = 8
    hist_bins: int = 16
    ema_tau: float = 12.0
    ttl_frames: int = 90
    round_start_grace: int = 18
    min_confidence: float = 0.35
    identity_confidence_gate_threshold: Optional[float] = 0.55
    actions_gate: Literal["locked", "anchors_ready", "any_assignment"] = "locked"
    # legacy compatibility knobs retained for settings/tests
    color_part_weights: Tuple[float, float, float] = (0.5, 0.3, 0.2)
    id_w_color: float = 0.7
    id_w_shape: float = 0.3
    strict_policy: Literal["infinite", "penalty"] = "infinite"
    side_bias: float = 0.05
    jump_thresh: float = 0.05
    u_delta: float = 0.22
    id_cooldown_frames: int = 6
    seed_check_interval_frames: int = 30
    seed_margin: float = 0.15
    missing_part_penalty: float = 0.15
    anchor_samples_min: int = 6
    anchor_samples_max: int = 12
    anchor_min_conf: float = 0.55
    anchor_max_iou: float = 0.12


class RoundGateCfg(BaseModel):
    luma_thr: float = 6.0
    ratio_thr: float = 0.9
    min_frames: int = 30
    warmup_frames: int = 10
    first_round_hud_optional: bool = True


class CaptureAsyncCfg(BaseModel):
    enabled: bool = False
    ring_size: int = 2
    drop_policy: Literal["latest", "oldest"] = "latest"


class CaptureCfg(BaseModel):
    async_cfg: CaptureAsyncCfg = Field(default_factory=CaptureAsyncCfg, alias="async")

    model_config = ConfigDict(populate_by_name=True)

    @property
    def async_(self) -> CaptureAsyncCfg:
        return self.async_cfg

    def __getattr__(self, item):
        if item == "async":
            return self.async_cfg
        raise AttributeError(item)


class MLPolicyCfg(BaseModel):
    kind: Literal["scripted", "ml"] = "scripted"
    inference_ms_budget: Optional[int] = None


class AppSettings(BaseModel):
    profile: Literal["dev", "bench", "bench_debug", "prod"] = "dev"
    identity_backend: Literal["legacy", "v3"] = "legacy"
    device: DeviceCfg = DeviceCfg()
    seed: SeedCfg = SeedCfg()
    video: VideoCfg = VideoCfg()
    capture: CaptureCfg = CaptureCfg()
    detector: DetectorCfg = DetectorCfg()
    tracker: TrackerCfg = TrackerCfg()
    hud: HUDCfg = HUDCfg()
    policy: PolicyCfg = PolicyCfg()
    ml: MLPolicyCfg = MLPolicyCfg()
    scheduler: SchedulerCfg = SchedulerCfg()
    input: InputCfg = InputCfg()
    renderer: RendererCfg = RendererCfg()
    telemetry: TelemetryCfg = TelemetryCfg()
    recorder: RecorderCfg = RecorderCfg()
    paths: PathsCfg = PathsCfg()
    identity: IdentityCfg = IdentityCfg()
    round_gate: RoundGateCfg = RoundGateCfg()
    defense: DefenseManagerCfg = Field(default_factory=DefenseManagerCfg)

    model_config = ConfigDict(frozen=True)

    @field_validator("video", mode="after")
    @classmethod
    def _fps_bounds(cls, v: VideoCfg) -> VideoCfg:
        assert 30 <= v.fps_target <= 240, "fps_target fuera de rango [30,240]"
        return v

    pipeline_log_path: Optional[str] = None
    pipeline_log_path: Optional[str] = None
    pipeline_log_path: Optional[str] = None
