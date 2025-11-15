"""
Hybrid CPU/GPU Erdős–Szemerédi empirical calculator
- CPU: Wild number finding (avoids JIT compilation issues)
- GPU: Pairwise sums/products (where the real speedup is)
Optimized for NVIDIA RTX 4090 on Windows without Visual Studio
"""

import numpy as np
import cupy as cp
from math import ceil, sqrt
import time
from tqdm import tqdm
from datetime import datetime
import json

def time_it(func):
    """Decorator to measure execution time."""
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        print(f"{func.__name__} took {end_time - start_time:.2f} seconds")
        return result
    return wrapper

@time_it
def primes_sieve_cpu(n):
    """Generate primes up to n using CPU Sieve of Eratosthenes."""
    print(f"Generating primes up to {n} on CPU...")
    sieve = np.ones(n + 1, dtype=bool)
    sieve[0:2] = False

    for i in range(2, int(sqrt(n)) + 1):
        if sieve[i]:
            sieve[i*i::i] = False

    result = np.where(sieve)[0]
    print(f"Found {len(result)} primes")
    return result

@time_it
def precompute_spf(limit):
    """Precompute smallest prime factor for each number up to limit (CPU)."""
    print(f"Precomputing smallest prime factors up to {limit:,}...")

    spf = np.arange(limit + 1, dtype=np.int32)
    spf[0] = spf[1] = 0

    for i in tqdm(range(2, int(sqrt(limit)) + 1), desc="Building SPF table"):
        if spf[i] == i:
            spf[i*i::i] = i

    print("SPF table completed")
    return spf

def get_factors_with_spf(n, spf):
    """Get unique prime factors using precomputed SPF table."""
    factors = []

    while n > 1:
        factor = spf[n]
        if len(factors) == 0 or factors[-1] != factor:
            factors.append(factor)
        n //= factor

    return factors

def is_wild(n, ps_set, spf, spf_limit):
    """Check if a number is wild (has all prime factors in ps_set)."""
    if n == 1:
        return True

    if n <= spf_limit:
        factors = get_factors_with_spf(n, spf)
    else:
        # For large n, use trial division
        factors = []
        temp_n = n

        for p in sorted(ps_set):
            if p * p > temp_n:
                break

            if temp_n % p == 0:
                factors.append(p)
                while temp_n % p == 0:
                    temp_n //= p

        if temp_n > 1:
            factors.append(temp_n)

    return all(f in ps_set for f in factors)

@time_it
def find_wild_numbers_cpu(N, ps=None, wildity=2/3):
    """Find all wild numbers up to N using CPU (fast enough, no compilation issues)."""
    print(f"Finding wild numbers up to {N:,} on CPU...")

    if ps is None:
        num_primes = ceil(wildity * len(bin(N)))
        all_primes = primes_sieve_cpu(1000)
        ps = all_primes[:num_primes]
        print(f"Using {len(ps)} primes: {ps.tolist()}")

    ps_set = set(ps.tolist() if isinstance(ps, np.ndarray) else ps)

    # Precompute SPF for better performance
    spf_limit = min(N, 10**6)
    spf = precompute_spf(spf_limit)

    # Find wild numbers with caching
    wild_cache = {1: True}

    def is_wild_cached(n):
        if n in wild_cache:
            return wild_cache[n]
        result = is_wild(n, ps_set, spf, spf_limit)
        wild_cache[n] = result
        return result

    wild_numbers = []
    for i in tqdm(range(1, N), desc="Finding wild numbers"):
        if is_wild_cached(i):
            wild_numbers.append(i)

    print(f"Total wild numbers found: {len(wild_numbers):,}")
    print(f"Density: {len(wild_numbers)/N:.6f}")

    return np.array(wild_numbers, dtype=np.int64)

@time_it
def calculate_unique_sums_products_gpu(L, chunk_size=10000):
    """
    Calculate unique sums and products using GPU.
    Uses only pre-compiled CuPy operations to avoid JIT compilation.
    """
    print(f"\nCalculating unique sums and products for {len(L):,} numbers on GPU...")

    n = len(L)

    # Monitor GPU memory
    mempool = cp.get_default_memory_pool()
    print(f"GPU memory before: {mempool.used_bytes() / 1e9:.2f} GB")

    # Transfer L to GPU once
    L_gpu = cp.array(L, dtype=cp.int64)

    # Use sets to track unique values (CPU-side for memory efficiency)
    unique_sums = set()
    unique_products = set()

    # Calculate total chunks
    total_chunks = (n + chunk_size - 1) // chunk_size
    total_operations = total_chunks * total_chunks

    print(f"Processing {total_chunks} × {total_chunks} = {total_operations} chunk pairs...")
    print(f"Chunk size: {chunk_size}")

    with tqdm(total=total_operations, desc="GPU processing chunks") as pbar:
        for i in range(0, n, chunk_size):
            chunk_a_end = min(i + chunk_size, n)
            L_chunk_a = L_gpu[i:chunk_a_end]

            for j in range(0, n, chunk_size):
                chunk_b_end = min(j + chunk_size, n)
                L_chunk_b = L_gpu[j:chunk_b_end]

                # Compute outer sum and product on GPU
                # These are pre-compiled operations in CuPy
                sums_chunk = L_chunk_a[:, cp.newaxis] + L_chunk_b
                products_chunk = L_chunk_a[:, cp.newaxis] * L_chunk_b

                # Flatten and get unique values for this chunk (on GPU)
                sums_flat = cp.unique(sums_chunk.ravel())
                products_flat = cp.unique(products_chunk.ravel())

                # Transfer to CPU and add to sets
                unique_sums.update(cp.asnumpy(sums_flat).tolist())
                unique_products.update(cp.asnumpy(products_flat).tolist())

                pbar.update(1)

                # Free GPU memory
                del sums_chunk, products_chunk, sums_flat, products_flat
                mempool.free_all_blocks()

            # Progress update
            if (i // chunk_size + 1) % 10 == 0:
                print(f"\nProcessed {i//chunk_size + 1}/{total_chunks} row chunks")
                print(f"Current unique sums: {len(unique_sums):,}")
                print(f"Current unique products: {len(unique_products):,}")
                print(f"GPU memory used: {mempool.used_bytes() / 1e9:.2f} GB")

    s = len(unique_sums)
    m = len(unique_products)

    print(f"\nFinal results:")
    print(f"Unique sums: {s:,}")
    print(f"Unique products: {m:,}")

    return s, m

@time_it
def run_experiment_hybrid(wildity_values, N_values, chunk_size=10000):
    """
    Run Erdős–Szemerédi experiments with hybrid CPU/GPU approach.

    Args:
        wildity_values: List of wildity parameters
        N_values: List of N values to test
        chunk_size: Chunk size for GPU pairwise operations
    """
    print("=" * 60)
    device = cp.cuda.Device()
    device_props = cp.cuda.runtime.getDeviceProperties(device.id)
    mem_info = device.mem_info
    print(f"GPU Device: {device_props['name'].decode('utf-8')}")
    print(f"CUDA Compute Capability: {device.compute_capability}")
    print(f"Total GPU Memory: {mem_info[1] / 1e9:.2f} GB")
    print(f"Available GPU Memory: {mem_info[0] / 1e9:.2f} GB")
    print(f"Mode: HYBRID (CPU for wild numbers, GPU for pairwise ops)")
    print("=" * 60)

    results = []

    for w in wildity_values:
        for N in N_values:
            print(f"\n{'='*60}")
            print(f"Experiment: w={w}, N={N:,}")
            print(f"{'='*60}")

            start_time = time.time()

            # Find wild numbers on CPU (avoids compilation issues)
            wild_numbers = find_wild_numbers_cpu(N, wildity=w)

            # Calculate density
            density = len(wild_numbers) / N

            # Calculate s/m ratio if there are enough wild numbers
            if len(wild_numbers) > 1:
                s, m = calculate_unique_sums_products_gpu(wild_numbers, chunk_size=chunk_size)

                s_larger = s > m
                s_m_ratio = s/m if m > 0 else float('inf')

                # Erdős–Szemerédi bound check
                eps = 0.1
                max_ratio = max(s, m) / (len(wild_numbers) ** (2 - eps))

                print("\n" + "="*60)
                print("RESULTS:")
                print("s bigger" if s_larger else "m bigger")
                print(f"s/m ratio: {s_m_ratio:.6f}")
                print(f"max(s,m) / |L|^(2-{eps}): {max_ratio:.6f}")
                print("="*60)
            else:
                s = m = None
                s_m_ratio = None
                max_ratio = None
                print("Too few wild numbers for analysis")

            end_time = time.time()
            total_time = end_time - start_time

            print(f"\nTotal experiment time: {total_time:.2f} seconds")

            # Record results
            results.append({
                'w': w,
                'N': N,
                'wild_count': len(wild_numbers),
                'density': density,
                's': s,
                'm': m,
                's_m_ratio': s_m_ratio,
                'max_ratio': max_ratio,
                'time': total_time
            })

            # Clear GPU memory
            cp.get_default_memory_pool().free_all_blocks()

    return results

def save_results(results, filename="gpu_results_hybrid.txt"):
    """Save results to file in human-readable format."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with open(filename, 'a') as f:
        f.write("\n" + "="*80 + "\n")
        f.write(f"Hybrid CPU/GPU Erdős–Szemerédi Results - {timestamp}\n")
        f.write("="*80 + "\n\n")

        for r in results:
            n_str = f"2^{int(np.log2(r['N']))}"
            f.write(f"Experiment: w={r['w']:.3f}, N={n_str} ({r['N']:,})\n")
            f.write(f"  Wild numbers found: {r['wild_count']:,}\n")
            f.write(f"  Density: {r['density']:.6f}\n")

            if r['s'] is not None:
                f.write(f"  Unique sums: {r['s']:,}\n")
                f.write(f"  Unique products: {r['m']:,}\n")
                f.write(f"  {'s bigger' if r['s'] > r['m'] else 'm bigger'}\n")
                f.write(f"  s/m ratio: {r['s_m_ratio']:.6f}\n")
                f.write(f"  max(s,m) / |L|^1.9: {r['max_ratio']:.6f}\n")

            f.write(f"  Time: {r['time']:.2f} seconds\n")
            f.write("\n")

    # Also save as JSON
    json_filename = filename.replace('.txt', '.json')
    with open(json_filename, 'a') as f:
        json.dump({
            'timestamp': timestamp,
            'results': results
        }, f, indent=2)
        f.write('\n')

    print(f"\nResults saved to {filename} and {json_filename}")

def main():
    """Main execution function."""

    print("Erdős–Szemerédi Hybrid CPU/GPU Calculator")
    print("="*60)

    # Try to import config
    try:
        from config import (WILDITY_VALUES, N_VALUES, CHUNK_SIZE,
                           WILD_BATCH_SIZE, EPSILON, SAVE_RESULTS, RESULTS_FILE)
        print("✓ Loaded configuration from config.py")
        RESULTS_FILE = RESULTS_FILE.replace('.txt', '_hybrid.txt')
    except ImportError:
        print("⚠ config.py not found, using default values")
        WILDITY_VALUES = [2/5, 1/2, 3/5]
        N_VALUES = [2**n for n in range(15, 22)]
        CHUNK_SIZE = 10000
        SAVE_RESULTS = True
        RESULTS_FILE = "gpu_results_hybrid.txt"

    print(f"\nConfiguration:")
    print(f"  Wildity values: {WILDITY_VALUES}")
    print(f"  N values: {[f'2^{int(np.log2(n))}' for n in N_VALUES]}")
    print(f"  Chunk size: {CHUNK_SIZE:,}")
    print()

    try:
        results = run_experiment_hybrid(WILDITY_VALUES, N_VALUES, chunk_size=CHUNK_SIZE)

        # Print summary
        print("\n" + "="*60)
        print("EXPERIMENT SUMMARY")
        print("="*60)
        print(f"{'w':<8} {'N':<12} {'|L|':<12} {'Density':<10} {'s/m':<12} {'Ratio':<12} {'Time(s)':<10}")
        print("-"*60)

        for r in results:
            n_str = f"2^{int(np.log2(r['N']))}"
            s_m_str = f"{r['s_m_ratio']:.4f}" if r['s_m_ratio'] else "N/A"
            ratio_str = f"{r['max_ratio']:.4f}" if r['max_ratio'] else "N/A"

            print(f"{r['w']:<8.2f} {n_str:<12} {r['wild_count']:<12,} {r['density']:<10.6f} "
                  f"{s_m_str:<12} {ratio_str:<12} {r['time']:<10.2f}")

        # Save results
        if SAVE_RESULTS:
            save_results(results, RESULTS_FILE)

    except Exception as e:
        print(f"\nError during execution: {e}")
        import traceback
        traceback.print_exc()

        print("\nTroubleshooting:")
        print("1. Make sure CuPy is installed: pip install cupy-cuda12x")
        print("2. Reduce chunk_size if running out of GPU memory")
        print("3. This hybrid version should work without Visual Studio!")

if __name__ == "__main__":
    main()
