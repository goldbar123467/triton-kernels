# LayerNorm Triton Kernel

## Math

**Forward:** `y = (x - μ) / √(σ² + ε) * γ + β`
**Backward:** `dx = rstd * (dy·γ - mean(dy·γ) - x̂·mean(dy·γ·x̂))`

Where `x̂ = (x - μ) * rstd`, `rstd = 1/√(σ² + ε)`

## Critical Rules

1. **FP32 accumulation** - Always compute mean/var in fp32, even for fp16 input
2. **Epsilon inside sqrt** - `sqrt(var + eps)` not `sqrt(var) + eps`
3. **Single-pass stats** - Load row once, compute mean, then variance from centered values
4. **Cache rstd** - Store for backward, don't recompute

## Block Size

```python
BLOCK = min(triton.next_power_of_2(N), 8192)
num_warps = min(max(BLOCK // 256, 1), 8)
```

Fused approach breaks at N > 64KB / element_size.

## Kernel Pattern

```python
@triton.jit
def ln_fwd(x_ptr, out_ptr, gamma_ptr, N, stride, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N

    x = tl.load(x_ptr + row * stride + offs, mask=mask).to(tl.float32)
    mean = tl.sum(x, 0) / N
    xc = x - mean
    var = tl.sum(xc * xc, 0) / N
    rstd = 1 / tl.sqrt(var + eps)
    xhat = xc * rstd

    gamma = tl.load(gamma_ptr + offs, mask=mask)
    tl.store(out_ptr + row * stride + offs, (xhat * gamma).to(tl.float16), mask=mask)
```

## File Structure

```
layernorm/
├── core/
│   └── kernel.py      # @triton.jit only, no torch
├── adapters/
│   ├── torch_op.py    # PyTorch wrapper + autograd
│   └── bench.py       # Benchmark harness
├── test_ln.py         # pytest
├── CLAUDE.md
└── rules.md
```

## Targets

- Correctness: < 1e-2 rtol vs torch.nn.LayerNorm (fp16)
- Speed: Beat PyTorch at N >= 4096
- Peak: ~900+ GB/s memory bandwidth at N=8192

## References

- triton-lang/triton/tutorials/05-layer-norm.py
- Dao-AILab/flash-attention/flash_attn/ops/triton/layer_norm.py
- linkedin/Liger-Kernel
