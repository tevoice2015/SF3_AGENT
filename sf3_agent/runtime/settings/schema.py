from pydantic import BaseModel, field_validator, ConfigDict
from typing import Literal, Optional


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


class HUDCfg(BaseModel):
    mode: Literal["ocr", "template", "mock"] = "template"
    expect_timer_fps: int = 60


class PolicyCfg(BaseModel):
    kind: Literal["scripted", "scripted_baseline", "simple_fighter", "ml_policy"] = (
        "scripted"
    )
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


class AppSettings(BaseModel):
    profile: Literal["dev", "bench", "bench_debug", "prod"] = "dev"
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

    model_config = ConfigDict(frozen=True)

    @field_validator("video", mode="after")
    @classmethod
    def _fps_bounds(cls, v: VideoCfg) -> VideoCfg:
        assert 30 <= v.fps_target <= 240, "fps_target fuera de rango [30,240]"
        return v
