"""
annotator/core/runtime.py
Execution-provider detection so ONNX inference uses the best available
accelerator: TensorRT / CUDA on the Jetson Orin, CoreML (Apple GPU + Neural
Engine) on macOS, DirectML on Windows, CPU everywhere else.

ONNX Runtime has no MPS provider -- on Apple Silicon the CoreML provider is the
equivalent path to the GPU/ANE, so that is what "MPS" maps to here.
"""
from __future__ import annotations

import platform

import onnxruntime as ort

# Preference order, best first. Each entry: (provider name, label, options).
_PREFERENCE = [
    ("TensorrtExecutionProvider", "TensorRT (NVIDIA)", {"trt_fp16_enable": True}),
    ("CUDAExecutionProvider", "CUDA (NVIDIA GPU)", {"device_id": 0}),
    ("CoreMLExecutionProvider", "CoreML (Apple GPU/ANE)", {"MLComputeUnits": "ALL"}),
    ("DmlExecutionProvider", "DirectML (Windows GPU)", {}),
    ("ROCMExecutionProvider", "ROCm (AMD GPU)", {}),
    ("CPUExecutionProvider", "CPU", {}),
]

# Providers that are present in wheels but are not local accelerators.
_IGNORED = {"AzureExecutionProvider"}


class AcceleratorInfo:
    """The chosen provider plus what else the machine offers."""

    def __init__(self, name: str, label: str, options: dict, available: list[str]):
        self.name = name
        self.label = label
        self.options = options
        self.available = available

    @property
    def is_gpu(self) -> bool:
        return self.name != "CPUExecutionProvider"

    def __str__(self) -> str:
        return self.label


def available_providers() -> list[str]:
    try:
        return [p for p in ort.get_available_providers() if p not in _IGNORED]
    except Exception:
        return ["CPUExecutionProvider"]


def detect_accelerator() -> AcceleratorInfo:
    """Pick the best provider this machine actually has."""
    have = available_providers()
    for name, label, options in _PREFERENCE:
        if name in have:
            return AcceleratorInfo(name, label, options, have)
    return AcceleratorInfo("CPUExecutionProvider", "CPU", {}, have)


def describe_runtime() -> str:
    """One-line summary for the UI / console banner."""
    acc = detect_accelerator()
    machine = f"{platform.system()} {platform.machine()}"
    return f"ONNX Runtime {ort.__version__} | {acc.label} | {machine}"


def make_session(model_path: str) -> tuple[ort.InferenceSession, AcceleratorInfo]:
    """Build an InferenceSession on the best provider, degrading gracefully.

    Provider option keys drift between ONNX Runtime releases and some builds
    advertise a provider that fails to initialise on the actual hardware, so
    each candidate is tried with options, then bare, before moving on.
    """
    acc = detect_accelerator()
    have = acc.available

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.log_severity_level = 3  # warnings only -- keeps provider chatter quiet

    # Candidate ladder: preferred provider (with then without options), then
    # every lesser provider, and finally plain CPU.
    candidates: list[tuple[list, str]] = []
    for name, label, options in _PREFERENCE:
        if name not in have:
            continue
        if options:
            candidates.append(([(name, options), "CPUExecutionProvider"], label))
        candidates.append(([name, "CPUExecutionProvider"], label))

    last_error: Exception | None = None
    for providers, label in candidates:
        try:
            session = ort.InferenceSession(model_path, sess_options=opts, providers=providers)
            active = session.get_providers()
            # Report what actually bound, not what we asked for.
            primary = next((p for p in active if p not in _IGNORED), "CPUExecutionProvider")
            resolved = next(
                (lbl for nm, lbl, _ in _PREFERENCE if nm == primary),
                primary,
            )
            return session, AcceleratorInfo(primary, resolved, {}, have)
        except Exception as exc:  # provider unavailable/misconfigured -> try next
            last_error = exc
            continue

    raise RuntimeError(
        f"Could not create an ONNX session for '{model_path}'. Last error: {last_error}"
    )
