from typing import Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, field_validator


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
    backend: Literal["mock", "yolov8"] = "mock"
    model_path: Optional[str] = None
    img_size: int = 384
    conf_thr: float = 0.35
    iou_thr: float = 0.45
    max_det: int = 64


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


class TelemetryCfg(BaseModel):
    enabled: bool = True
    log_each_n_frames: int = 60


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


class AppSettings(BaseModel):
    profile: Literal["dev", "bench", "bench_debug", "prod"] = "dev"
    identity_backend: Literal["legacy", "v3"] = "legacy"
    device: DeviceCfg = DeviceCfg()
    seed: SeedCfg = SeedCfg()
    video: VideoCfg = VideoCfg()
    detector: DetectorCfg = DetectorCfg()
    tracker: TrackerCfg = TrackerCfg()
    hud: HUDCfg = HUDCfg()
    policy: PolicyCfg = PolicyCfg()
    scheduler: SchedulerCfg = SchedulerCfg()
    input: InputCfg = InputCfg()
    renderer: RendererCfg = RendererCfg()
    telemetry: TelemetryCfg = TelemetryCfg()
    recorder: RecorderCfg = RecorderCfg()
    paths: PathsCfg = PathsCfg()
    identity: IdentityCfg = IdentityCfg()
    round_gate: RoundGateCfg = RoundGateCfg()

    model_config = ConfigDict(frozen=True)

    @field_validator("video", mode="after")
    @classmethod
    def _fps_bounds(cls, v: VideoCfg) -> VideoCfg:
        assert 30 <= v.fps_target <= 240, "fps_target fuera de rango [30,240]"
        return v

    pipeline_log_path: Optional[str] = None
    pipeline_log_path: Optional[str] = None
    pipeline_log_path: Optional[str] = None
