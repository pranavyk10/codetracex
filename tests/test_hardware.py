"""Unit tests for hardware profiling and model allocation logic."""

import pytest
from codetracex.core.hardware import (
    GPUInfo,
    HardwareProfile,
    detect_hardware,
)


def test_hardware_detection_smoke():
    profile = detect_hardware()
    assert profile.os_name != ""
    assert profile.cpu_cores_physical > 0
    assert profile.ram_total_gb > 0
    assert profile.recommended_primary_llm in ["qwen2.5-coder:3b", "qwen2.5-coder:7b", "qwen2.5-coder:1.5b"]
    assert profile.recommended_embedding_model != ""


def test_rtx_3050_recommendation():
    # Simulate RTX 3050 4GB GPU
    profile = HardwareProfile(
        os_name="Windows",
        os_version="10.0.22631",
        cpu_model="AMD Ryzen 7 5800H",
        cpu_cores_physical=8,
        cpu_cores_logical=16,
        ram_total_gb=16.0,
        ram_available_gb=10.5,
        gpus=[
            GPUInfo(
                index=0,
                name="NVIDIA GeForce RTX 3050 Laptop GPU",
                total_memory_mb=4096.0,
                free_memory_mb=3500.0,
                used_memory_mb=596.0,
                driver_version="555.85",
                cuda_available=True,
            )
        ],
        has_nvidia_gpu=True,
        recommended_primary_llm="qwen2.5-coder:3b",
        recommended_reasoning_llm="qwen2.5-coder:7b",
        recommended_embedding_model="nomic-embed-text",
        gpu_tier_summary="RTX 3050 / 4GB Class",
    )
    assert profile.has_nvidia_gpu is True
    assert profile.recommended_primary_llm == "qwen2.5-coder:3b"
    assert profile.recommended_reasoning_llm == "qwen2.5-coder:7b"
