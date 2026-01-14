```
  ████████╗██████╗ ██╗████████╗ ██████╗ ███╗   ██╗
  ╚══██╔══╝██╔══██╗██║╚══██╔══╝██╔═══██╗████╗  ██║
     ██║   ██████╔╝██║   ██║   ██║   ██║██╔██╗ ██║
     ██║   ██╔══██╗██║   ██║   ██║   ██║██║╚██╗██║
     ██║   ██║  ██║██║   ██║   ╚██████╔╝██║ ╚████║
     ╚═╝   ╚═╝  ╚═╝╚═╝   ╚═╝    ╚═════╝ ╚═╝  ╚═══╝
              ██╗  ██╗███████╗██████╗ ███╗   ██╗███████╗██╗     ███████╗
              ██║ ██╔╝██╔════╝██╔══██╗████╗  ██║██╔════╝██║     ██╔════╝
              █████╔╝ █████╗  ██████╔╝██╔██╗ ██║█████╗  ██║     ███████╗
              ██╔═██╗ ██╔══╝  ██╔══██╗██║╚██╗██║██╔══╝  ██║     ╚════██║
              ██║  ██╗███████╗██║  ██║██║ ╚████║███████╗███████╗███████║
              ╚═╝  ╚═╝╚══════╝╚═╝  ╚═╝╚═╝  ╚═══╝╚══════╝╚══════╝╚══════╝
```

<p align="center">
  <strong>High-performance GPU kernels written in OpenAI Triton</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.9+-blue.svg" alt="Python 3.9+">
  <img src="https://img.shields.io/badge/triton-2.1+-green.svg" alt="Triton 2.1+">
  <img src="https://img.shields.io/badge/pytorch-2.0+-red.svg" alt="PyTorch 2.0+">
  <img src="https://img.shields.io/badge/cuda-11.8+-yellow.svg" alt="CUDA 11.8+">
  <img src="https://img.shields.io/badge/license-MIT-lightgrey.svg" alt="MIT License">
</p>

---

## Kernels

| Kernel | Description | Status |
|--------|-------------|--------|
| **Flash Attention** | Memory-efficient attention with online softmax | ✅ Working |
| **LayerNorm** | Fused layer normalization (fwd + bwd) | 🚧 In Progress |
| **GEMM + SiLU** | Fused matrix multiply with SiLU activation | 🚧 In Progress |

## Quick Start

```bash
# Clone
git clone https://github.com/goldbar123467/triton-kernels.git
cd triton-kernels

# Install
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Test
pytest attention/test_attn.py -v

# Benchmark
PYTHONPATH=attention python -m adapters.bench
```

## Project Structure

```
triton-kernels/
├── attention/
│   ├── core/
│   │   └── flash_attn.py      # Flash Attention kernel
│   ├── adapters/
│   │   ├── torch_op.py        # PyTorch wrapper
│   │   └── bench.py           # Benchmark harness
│   └── test_attn.py           # Correctness tests
├── layernorm/
│   ├── core/                  # LayerNorm kernel
│   ├── adapters/              # PyTorch wrapper
│   ├── CLAUDE.md              # Technical spec
│   └── rules.md               # Coding standards
├── gemm_silu/
│   └── ...                    # Fused GEMM+SiLU
└── requirements.txt
```

## Flash Attention

Block-wise attention computation with O(1) memory complexity per query block.

```python
from attention import flash_attention

# q, k, v: (batch, heads, seq_len, head_dim)
out = flash_attention(q, k, v)
```

### Algorithm

1. Load Q block (stays in SRAM)
2. Loop over K,V blocks → compute QK^T per tile
3. Online softmax: `m_new = max(m_old, m_curr)`, rescale with `exp(m_old - m_new)`
4. Accumulate: `attn @ V` with correction factors
5. Normalize by softmax denominator

### Benchmark (RTX 4090)

```
Seq Len   Flash (ms)   PyTorch SDPA (ms)
   256        0.49            0.04
   512        1.94            0.08
  1024        7.41            0.26
  2048       29.69            0.95
  4096      118.31            3.65
```

> Note: PyTorch SDPA uses cuDNN's flash attention. This implementation prioritizes correctness and readability over maximum performance.

## Design Principles

Following [hexagonal architecture](https://en.wikipedia.org/wiki/Hexagonal_architecture_(software)):

- **`core/`** — Pure Triton kernels, no framework dependencies
- **`adapters/`** — PyTorch wrappers, benchmarks, I/O
- **`test_*.py`** — Correctness tests against reference implementations

### Code Style

- Terse variable names: `q`, `k`, `v`, `acc`, `m_i`, `l_i`
- FP32 accumulation for numerical stability
- Minimal comments — code should be self-explanatory
- No premature abstraction

## Testing

All kernels are tested against PyTorch reference implementations:

```bash
# Run all tests
pytest -v

# Run with coverage
pytest --cov=. --cov-report=term-missing

# Skip if no GPU
pytest -v  # Tests auto-skip without CUDA
```

Tolerance: `rtol=1e-2, atol=1e-2` for FP16 operations.

## Requirements

- Python 3.9+
- PyTorch 2.0+
- Triton 2.1+
- CUDA 11.8+ with compatible GPU

## References

- [Triton Tutorials](https://triton-lang.org/main/getting-started/tutorials/)
- [Flash Attention Paper](https://arxiv.org/abs/2205.14135)
- [Flash Attention 2](https://arxiv.org/abs/2307.08691)
- [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention)
- [LinkedIn/Liger-Kernel](https://github.com/linkedin/Liger-Kernel)

## License

MIT
