# Lean, Non-AI Code Rules for Triton Kernels

## AI Code Anti-Patterns (AVOID)

### Over-Documentation
- **NO** comment on every line explaining what it does
- **NO** docstrings that restate function names ("This function adds two numbers")
- **NO** inline comments for trivial operations (`x = x + 1  # increment x`)
- **YES** comments only for WHY, not WHAT
- **YES** comments for non-obvious performance choices or algorithm rationale

### Verbose Naming
- **NO** `calculateAndReturnTheUserDataFromDatabase()`
- **NO** `temporary_variable_for_storing_intermediate_result`
- **YES** `get_user_data()` or `user_data`
- **YES** domain-specific shorthand (`pid` > `program_identifier`, `ptr` > `pointer`)
- **YES** single letters for math/loop vars when context is clear (`x`, `y`, `i`)

### Premature Abstraction
- **NO** base class with single implementation
- **NO** factory patterns for 1-2 similar functions
- **NO** "might need later" code paths
- **RULE** Write it twice before abstracting (WET principle)
- **RULE** Wait for 3rd use case before extracting shared logic

### Excessive Edge Cases
- **NO** handling edge cases that don't exist yet
- **NO** defensive checks for impossible states
- **YES** handle actual requirements only
- **YES** fail fast on invalid input (no silent fallbacks)

### Over-Engineering
- **NO** configuration systems for 3 parameters
- **NO** plugin architectures for fixed functionality
- **NO** generic solutions when specific is simpler
- **RULE** Build for today, refactor for tomorrow

## YAGNI Principles

### Core Rules
1. **Implement only what's needed NOW**
2. **No "future-proofing" code**
3. **No features for hypothetical use cases**
4. **Refactoring is cheaper than maintaining unused code**

### Application to Kernels
- Start with simplest working kernel
- Add optimizations when benchmarks show bottlenecks
- No multi-backend support until 2nd backend exists
- No autotuning until manual tuning proves insufficient

## Hexagonal Architecture for Kernels (Minimal)

### Structure
```
project/
├── core/               # Pure kernel logic (no I/O)
│   ├── matmul.py      # @triton.jit kernels only
│   └── softmax.py
├── adapters/          # I/O, framework bindings
│   ├── torch_ops.py   # PyTorch wrappers
│   └── benchmark.py   # Performance tests
└── ports/             # Interfaces (if needed)
    └── ops.py         # Abstract operation signatures
```

### Rules for Small Projects
- **core/** = `.jit` decorated kernels only, pure computation
- **adapters/** = PyTorch integration, memory allocation, profiling
- **ports/** = SKIP until you have 2+ adapters (YAGNI!)
- No cross-layer imports: core never imports adapters
- Keep it flat: no nested adapter hierarchies

### When Hexagonal is Overkill
- Single kernel with single integration → just 2 files (`kernel.py`, `op.py`)
- Under 500 LOC → flat structure is fine
- Proof of concept → skip architecture

## Triton Kernel Code Style

### Naming Conventions (from official Triton + PyTorch)
```python
# Pointers: suffix _ptr
x_ptr, y_ptr, output_ptr

# Constants: UPPER_SNAKE_CASE with tl.constexpr
BLOCK_SIZE: tl.constexpr, NUM_WARPS: tl.constexpr

# Runtime vars: snake_case
block_start, offsets, mask

# Math vars: single letter when obvious
x, y, acc, i, j

# Avoid: calculateBlockStartOffset → block_start
```

### Comment Density
- **1 comment per 5-10 lines** of complex logic (not per line!)
- Document non-obvious performance choices:
  ```python
  # Load into SRAM for reuse across reduction
  x = tl.load(x_ptr + offsets, mask=mask)
  ```
- Skip comments for standard patterns:
  ```python
  # NO: "Get program ID"
  pid = tl.program_id(axis=0)
  ```

### File Organization
```python
# 1. Imports (grouped: stdlib, triton, torch)
import triton
import triton.language as tl
import torch

# 2. Kernel definitions (@triton.jit)
@triton.jit
def kernel_fn(...):
    pass

# 3. Helper/wrapper functions
def op(x, y):
    grid = lambda meta: (cdiv(x.numel(), meta['BLOCK_SIZE']),)
    kernel_fn[grid](...)
    return result

# 4. Autotune configs (if needed)
@triton.autotune(configs=[...], key=['n'])
def optimized_kernel(...):
    pass
```

### Code Structure Pattern
```python
@triton.jit
def kernel(ptr_in, ptr_out, n, BLOCK: tl.constexpr):
    # 1. Compute program position
    pid = tl.program_id(0)

    # 2. Calculate offsets
    offs = pid * BLOCK + tl.arange(0, BLOCK)

    # 3. Load with masking
    mask = offs < n
    x = tl.load(ptr_in + offs, mask=mask)

    # 4. Compute
    result = x * 2

    # 5. Store
    tl.store(ptr_out + offs, result, mask=mask)
```

## Professional Kernel Code Practices

### From NVIDIA/PyTorch Standards
- **NO** thrust library in PyTorch kernels
- **NO** raw CUDA APIs (`cudaMalloc`), use caching allocators
- **NO** host-device syncs unless absolutely necessary
- **YES** reuse existing utilities (block calculations, atomics, reductions)
- **YES** use CUB for common ops (sort, scan, reduce)
- **YES** template kernels by dtype with `AT_DISPATCH_*` macros

### Error Handling
- Check tensor shapes at wrapper level, not in kernel
- Use assertions for impossible states (debug only)
- Fail fast with clear error messages
- No silent fallbacks or default behaviors

### Performance
- Profile first, optimize second
- Use `torch.cuda.synchronize()` before benchmarking
- Warm up kernels before timing (CUDA context init)
- Document why an optimization exists in comments

## Production Readiness Checklist

### Before Code is "Done"
- [ ] Syntactically valid, runs without errors
- [ ] Handles actual edge cases (empty tensors, boundary conditions)
- [ ] At least one test for happy path
- [ ] No TODOs without GitHub issues
- [ ] No dead/commented code
- [ ] Type hints on public functions (Python)
- [ ] Fails loudly when assumptions break

### Code Quality
- [ ] Another engineer can understand it without you
- [ ] Functions do ONE thing
- [ ] No magic numbers (use named constants)
- [ ] Consistent naming throughout file
- [ ] Lintable and type-checkable

### Architecture
- [ ] Business logic separated from I/O
- [ ] No circular dependencies
- [ ] Clear module boundaries
- [ ] Imports only from expected layers

## Red Flags Checklist

### This Code Looks AI-Generated If:
- [ ] Every line has a comment
- [ ] Variable names are 4+ words long
- [ ] Abstract base class with one implementation
- [ ] Helper functions used once
- [ ] Try/except around everything with generic handlers
- [ ] Overly consistent style (no human "fingerprints")
- [ ] Comments restate code: `# Add x and y` above `z = x + y`
- [ ] Defensive checks for theoretically impossible states

### Fix By:
- Delete 80% of comments, keep only "why" comments
- Shorten names to domain standard (`pid` not `program_identifier`)
- Inline single-use abstractions
- Remove unused error handling
- Allow natural style variation
- Trust type system over runtime checks

## Quick Reference Card

### Writing Lean Kernel Code
1. **Start simple**: Naive implementation first, optimize when proven slow
2. **Name tersely**: `x_ptr`, `block_start`, `acc` (not `input_tensor_memory_pointer`)
3. **Comment sparingly**: Only for "why" and non-obvious choices
4. **Abstract reluctantly**: Wait for 3rd duplicate before extracting
5. **Separate concerns**: Pure kernels in `core/`, PyTorch in `adapters/`
6. **Test minimally**: One happy path test per kernel, add edge cases as found
7. **Document intentionally**: What problem does this solve? (not how it works)

### Examples From Production

**Good (Liger-Kernel style):**
```python
@triton.jit
def rms_norm_kernel(x_ptr, w_ptr, out_ptr, stride, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + row * stride + offs, mask=offs < N)
    var = tl.sum(x * x, axis=0) / N
    rstd = 1 / tl.sqrt(var + eps)
    out = x * rstd * tl.load(w_ptr + offs, mask=offs < N)
    tl.store(out_ptr + row * stride + offs, out, mask=offs < N)
```

**Bad (AI-generated style):**
```python
@triton.jit
def perform_root_mean_square_normalization_kernel(
    input_tensor_pointer,  # Pointer to input tensor
    weight_tensor_pointer,  # Pointer to weight tensor
    output_tensor_pointer,  # Pointer to output tensor
    stride_value,  # Stride between rows
    normalization_dimension,  # Dimension to normalize over
    epsilon_value,  # Small constant for numerical stability
    BLOCK_SIZE: tl.constexpr  # Block size for computation
):
    # Get the current program's row identifier
    current_row_id = tl.program_id(0)

    # Calculate offsets for accessing tensor elements
    element_offsets = tl.arange(0, BLOCK_SIZE)

    # Load input tensor values for current row with boundary checking
    input_values = tl.load(
        input_tensor_pointer + current_row_id * stride_value + element_offsets,
        mask=element_offsets < normalization_dimension
    )

    # Calculate variance of input values
    variance_value = tl.sum(input_values * input_values, axis=0) / normalization_dimension

    # Calculate reciprocal standard deviation with epsilon for stability
    reciprocal_standard_deviation = 1 / tl.sqrt(variance_value + epsilon_value)

    # Load weight values with boundary checking
    weight_values = tl.load(
        weight_tensor_pointer + element_offsets,
        mask=element_offsets < normalization_dimension
    )

    # Perform normalization and scaling
    normalized_output = input_values * reciprocal_standard_deviation * weight_values

    # Store results with boundary checking
    tl.store(
        output_tensor_pointer + current_row_id * stride_value + element_offsets,
        normalized_output,
        mask=element_offsets < normalization_dimension
    )
```

### The Difference
- **Good**: 8 lines, 0 inline comments, 1-2 word variable names, obvious flow
- **Bad**: 35 lines, 12 comments, 3-5 word variable names, restates code
- **Result**: Good code is 77% shorter and 10x more readable

---

## Sources

This ruleset synthesized from:
- [Why AI-Generated Code Feels Weird](https://dev.to/unknown_destroyer_f353870/why-ai-generated-code-feels-weird-1bd2)
- [8 AI Code Generation Mistakes Devs Must Fix To Win 2026](https://vocal.media/futurism/8-ai-code-generation-mistakes-devs-must-fix-to-win-2026)
- [Martin Fowler: YAGNI](https://martinfowler.com/bliki/Yagni.html)
- [YAGNI Principle in Software Development](https://www.geeksforgeeks.org/software-engineering/what-is-yagni-principle-you-arent-gonna-need-it/)
- [OpenAI Triton Introduction](https://openai.com/index/triton/)
- [Getting Started with Triton Tutorial](https://medium.com/ai-insights-cobet/getting-started-with-triton-a-step-by-step-tutorial-ddc18a186295)
- [Hexagonal Architecture - AWS](https://docs.aws.amazon.com/prescriptive-guidance/latest/cloud-design-patterns/hexagonal-architecture.html)
- [Ports and Adapters Pattern](https://dev.to/rafaeljcamara/ports-and-adapters-hexagonal-architecture-547c)
- [PyTorch CUDA Basics Wiki](https://github.com/pytorch/pytorch/wiki/CUDA-basics)
- [NVIDIA CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html)
- [LinkedIn Liger-Kernel](https://github.com/linkedin/Liger-Kernel)
- [Triton Official Repository](https://github.com/triton-lang/triton)
- [WET vs AHA: Avoiding Premature Abstraction](https://www.codewithseb.com/blog/wet-vs-aha-avoiding-premature-abstraction-in-frontend-development)
- [Avoiding Premature Software Abstractions](https://betterprogramming.pub/avoiding-premature-software-abstractions-8ba2e990930a)
