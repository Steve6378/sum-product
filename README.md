# Erdős–Szemerédi Theorem: GPU-Accelerated Empirical Analysis

This repository contains GPU-accelerated code for empirically testing the **Erdős–Szemerédi theorem**, which states that for any finite set A of integers:

**max(|A+A|, |A·A|) ≥ |A|^(1+c)**

We're investigating whether the bound is closer to **|A|^(2-ε)** using sets of **wild numbers** (numbers with restricted prime factors / smooth numbers).

## Mathematical Background

**Wild Numbers**: A number n is "wild" if all its prime factors belong to a restricted set `ps`. These are also known as smooth or friable numbers.

**Key Insight**: For smooth number sets:
- **Product set A·A** stays smooth (closed under multiplication)
- **Sum set A+A** can introduce new larger primes (escapes smoothness)
- This asymmetry makes |A+A| >> |A·A| for large smooth sets

**Experiment Goal**: Measure `max(|A+A|, |A·A|) / |A|^(2-ε)` for various N and wildity parameters.

## Setup Instructions (Windows + RTX 4090)

### 1. Install CUDA Toolkit

Your RTX 4090 requires CUDA 12.x:
1. Download from: https://developer.nvidia.com/cuda-downloads
2. Install CUDA Toolkit 12.x
3. Verify: Open Command Prompt and run `nvcc --version` or `nvidia-smi`

### 2. Install Python Dependencies

```bash
# Create virtual environment (recommended)
python -m venv venv
venv\Scripts\activate

# Install NumPy and tqdm
pip install numpy tqdm

# Install CuPy for CUDA 12.x (check your CUDA version first!)
pip install cupy-cuda12x

# Verify CuPy installation
python -c "import cupy as cp; print(cp.cuda.Device().name)"
```

**If you have CUDA 11.x instead:**
```bash
pip install cupy-cuda11x
```

### 3. Verify GPU Setup

```bash
python -c "import cupy as cp; dev = cp.cuda.Device(); props = cp.cuda.runtime.getDeviceProperties(dev.id); print(f'GPU: {props[\"name\"].decode()}'); print(f'Memory: {dev.mem_info[1]/1e9:.1f} GB')"
```

## Usage

### Basic GPU Execution

```bash
python gpu_erdos_szemeredi.py
```

This will run the default configuration:
- Wildity values: [2/5, 1/2, 3/5]
- N values: 2^10 to 2^21 (1024 to 2,097,152)
- Chunk size: 10,000 (tuned for 24GB VRAM)

### Customizing Parameters

Edit `gpu_erdos_szemeredi.py` in the `main()` function:

```python
# Scale up N values
N_values = [2**n for n in range(15, 28)]  # 2^15 to 2^27

# Adjust wildity
wildity_values = [1/3, 1/2, 2/3, 1]

# Tune chunk size based on GPU memory
chunk_size = 15000  # Larger = faster but more VRAM
```

### GPU Memory Tuning

The RTX 4090 has **24GB VRAM**. Adjust `chunk_size` if you run out of memory:

- `chunk_size = 5000`: Safe, uses ~2GB per chunk pair
- `chunk_size = 10000`: Default, uses ~8GB per chunk pair
- `chunk_size = 15000`: Aggressive, uses ~18GB per chunk pair

If you get OOM errors, reduce chunk_size.

## Performance Expectations

**RTX 4090 Performance** (estimated):

| N | |L| (wild numbers) | Pairwise Ops | Expected Time |
|---|---|---|---|
| 2^15 | ~5,000 | ~25M | ~1 sec |
| 2^20 | ~100,000 | ~10B | ~30 sec |
| 2^25 | ~3M | ~9T | ~2-5 hours |
| 2^28 | ~25M | ~600T | ~1-2 days |

**GPU vs CPU Speedup**: Expect **100-1000x** faster for pairwise operations!

## Output Interpretation

For each experiment, you'll see:

```
Experiment: w=0.5, N=65536
ps = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31]
Total wild numbers found: 12,345
Density: 0.188477

Unique sums: 56,789,012
Unique products: 23,456,789
s bigger
s/m ratio: 2.421234
max(s,m) / |L|^(2-0.1): 3.234567
```

**Interpretation**:
- `Density`: Fraction of numbers up to N that are wild
- `s bigger/m bigger`: Which set (sum or product) is larger
- `s/m ratio`: How much larger the sumset is
- `max(s,m) / |L|^(2-0.1)`: Erdős–Szemerédi bound check
  - If this ratio stays **bounded** → supports |A|^(2-ε) conjecture
  - If it **grows** → bound might be weaker

## File Structure

```
sum-product/
├── gpu_erdos_szemeredi.py       # GPU-accelerated version (NEW!)
├── requirements.txt              # Python dependencies
├── README.md                     # This file
└── legacy_empirical/            # Original CPU implementations
    ├── script_magicml.py        # Text processing
    ├── script_magicml_big.py    # CPU version with Numba
    ├── Empirical MagicML.ipynb  # Original notebook
    └── *.txt                    # Results
```

## Troubleshooting

### CuPy Installation Issues

**Error: "No module named 'cupy'"**
```bash
pip install cupy-cuda12x  # or cupy-cuda11x
```

**Error: "CUDA not found"**
- Install CUDA Toolkit from NVIDIA
- Make sure `nvcc` is in your PATH
- Restart terminal after installation

**Error: "cuDNN library not found"**
- CuPy includes cuDNN, but you may need to install it separately
- Download from: https://developer.nvidia.com/cudnn

### Out of Memory Errors

**Error: "cupy.cuda.memory.OutOfMemoryError"**

Reduce chunk_size in `main()`:
```python
chunk_size = 5000  # or even 2000
```

Or process smaller N values first.

### Performance Issues

**GPU not being used?**
```bash
# Monitor GPU usage while running
nvidia-smi -l 1
```

You should see high GPU utilization (>90%) during pairwise operations.

## Next Steps

1. **Start small**: Run with default settings first
2. **Monitor memory**: Watch `nvidia-smi` to see VRAM usage
3. **Scale up**: Gradually increase N values and chunk_size
4. **Analyze results**: Look for patterns in the bound ratios

## References

- **Erdős–Szemerédi theorem**: Erdős, P.; Szemerédi, E. (1983). "On sums and products of integers"
- **Smooth numbers**: Numbers with small prime factors, critical for this analysis
- **CuPy documentation**: https://docs.cupy.dev/

---

**Questions or issues?** Check the troubleshooting section or verify your CUDA setup.
