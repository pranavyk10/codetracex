"""Hardware profiling, GPU/VRAM detection, and model allocation advisor."""

import os
import shutil
import subprocess
import platform
import psutil
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field


class GPUInfo(BaseModel):
    """Details of detected GPU hardware."""
    index: int = 0
    name: str = "Unknown GPU"
    total_memory_mb: float = 0.0
    free_memory_mb: float = 0.0
    used_memory_mb: float = 0.0
    driver_version: Optional[str] = None
    cuda_available: bool = False


class HardwareProfile(BaseModel):
    """System hardware specification and LLM capability recommendations."""
    os_name: str
    os_version: str
    cpu_model: str
    cpu_cores_physical: int
    cpu_cores_logical: int
    ram_total_gb: float
    ram_available_gb: float
    gpus: List[GPUInfo] = Field(default_factory=list)
    has_nvidia_gpu: bool = False
    recommended_primary_llm: str = "qwen2.5-coder:3b"
    recommended_reasoning_llm: str = "qwen2.5-coder:7b"
    recommended_embedding_model: str = "nomic-embed-text"
    recommended_embedding_provider: str = "ollama"
    gpu_tier_summary: str = ""


def _query_nvidia_smi() -> List[GPUInfo]:
    """Query nvidia-smi CLI for accurate NVIDIA GPU memory and driver status."""
    gpus = []
    nvidia_smi_path = shutil.which("nvidia-smi")
    if not nvidia_smi_path:
        return gpus

    try:
        query_cmd = [
            nvidia_smi_path,
            "--query-gpu=index,name,memory.total,memory.free,memory.used,driver_version",
            "--format=csv,noheader,nounits"
        ]
        result = subprocess.run(
            query_cmd,
            capture_output=True,
            text=True,
            timeout=5,
            check=True
        )
        for line in result.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 6:
                gpus.append(GPUInfo(
                    index=int(parts[0]),
                    name=parts[1],
                    total_memory_mb=float(parts[2]),
                    free_memory_mb=float(parts[3]),
                    used_memory_mb=float(parts[4]),
                    driver_version=parts[5],
                    cuda_available=True
                ))
    except Exception:
        # Fallback if nvidia-smi fails or hangs
        pass
    return gpus


def detect_hardware() -> HardwareProfile:
    """Detect complete system hardware topology and compute model recommendation."""
    # OS and CPU
    os_name = platform.system()
    os_version = platform.version()
    cpu_model = platform.processor() or platform.machine()
    cores_physical = psutil.cpu_count(logical=False) or 4
    cores_logical = psutil.cpu_count(logical=True) or 8

    # RAM
    vmem = psutil.virtual_memory()
    ram_total_gb = round(vmem.total / (1024 ** 3), 2)
    ram_available_gb = round(vmem.available / (1024 ** 3), 2)

    # GPUs
    gpus = _query_nvidia_smi()
    has_nvidia = len(gpus) > 0

    # Model recommendations based on detected hardware
    if has_nvidia:
        max_vram_mb = max(g.total_memory_mb for g in gpus)
        if max_vram_mb >= 12000:
            primary = "qwen2.5-coder:7b"
            reasoning = "qwen2.5-coder:14b"
            summary = f"High-tier GPU ({round(max_vram_mb/1024, 1)}GB VRAM). Full 7B/14B GPU offloading supported."
        elif max_vram_mb >= 6000:
            primary = "qwen2.5-coder:7b"
            reasoning = "qwen2.5-coder:7b"
            summary = f"Mid-tier GPU ({round(max_vram_mb/1024, 1)}GB VRAM). Fast 7B GPU offload supported."
        elif max_vram_mb >= 3500:
            # Typical RTX 3050 4GB Laptop
            primary = "qwen2.5-coder:3b"
            reasoning = "qwen2.5-coder:7b"
            summary = f"RTX 3050 / 4GB Class ({round(max_vram_mb/1024, 1)}GB VRAM). 100% GPU offload for 3B (45-55 t/s), hybrid offload for 7B."
        else:
            primary = "qwen2.5-coder:1.5b"
            reasoning = "qwen2.5-coder:3b"
            summary = f"Entry GPU ({round(max_vram_mb/1024, 1)}GB VRAM). 1.5B/3B lightweight models recommended."
    else:
        if ram_total_gb >= 16:
            primary = "qwen2.5-coder:3b"
            reasoning = "qwen2.5-coder:7b"
            summary = f"CPU Inference ({ram_total_gb}GB RAM). Fast quantized 3B or Cloud API fallback recommended."
        else:
            primary = "qwen2.5-coder:1.5b"
            reasoning = "qwen2.5-coder:3b"
            summary = "Low-spec CPU. 1.5B local or Cloud Fallback (Groq / Gemini Flash) recommended."

    return HardwareProfile(
        os_name=os_name,
        os_version=os_version,
        cpu_model=cpu_model,
        cpu_cores_physical=cores_physical,
        cpu_cores_logical=cores_logical,
        ram_total_gb=ram_total_gb,
        ram_available_gb=ram_available_gb,
        gpus=gpus,
        has_nvidia_gpu=has_nvidia,
        recommended_primary_llm=primary,
        recommended_reasoning_llm=reasoning,
        recommended_embedding_model="nomic-embed-text",
        recommended_embedding_provider="ollama",
        gpu_tier_summary=summary,
    )
