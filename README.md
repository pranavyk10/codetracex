# CodeTraceX

> Production Codebase Intelligence & Software Engineering Graph-RAG System with a Developer-Native Terminal CLI.

## Overview

CodeTraceX transforms complex repositories into structured AST symbol graphs and vector embeddings, enabling lightning-fast, high-precision architectural queries, symbol traces, blast radius analysis, and temporal Git reasoning.

Engineered to run **100% locally** on consumer hardware (e.g. RTX 3050 4GB VRAM / 16GB RAM) with seamless zero-cost cloud fallback.

## Phase 1: Local Model Engine & Provider Abstraction

- **Multi-Provider Unified LLM Client**: Native support for local Ollama models (`qwen2.5-coder:3b`, `qwen2.5-coder:7b`, `deepseek-r1`) and cloud providers (Groq, Gemini, DeepSeek, OpenAI).
- **Unified Embedding Client**: Dual-engine embedding generation supporting Ollama and local `sentence-transformers` models.
- **Hardware & VRAM Detection**: Automated hardware detection and dynamic model recommendation tailored for RTX 3050 4GB.
- **Diagnostics & Benchmarking**: Real-time throughput (tokens/sec), first-token latency (TTFT), and memory benchmark suites.

## Quickstart

```bash
# 1. Check system diagnostics & hardware recommendation
python -m codetracex.cli.main doctor

# 2. Run model performance benchmark
python -m codetracex.cli.main benchmark

# 3. Test interactive query/chat
python -m codetracex.cli.main chat --prompt "Explain the architecture of an event-driven system"
```
