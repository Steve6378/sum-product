"""
GPU-accelerated Erdős–Szemerédi empirical calculations
Optimized for NVIDIA RTX 4090 on Windows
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
def primes_sieve_gpu(n):
    """Generate primes up to n using GPU-accelerated sieve."""
    print(f"Generating primes up to {n} on GPU...")

    # Use CPU for sieve (more memory efficient for this part)
    sieve = np.ones(n + 1, dtype=np.bool_)
    sieve[0:2] = False

    for i in range(2, int(sqrt(n)) + 1):
        if sieve[i]:
            sieve[i*i::i] = False

    result = np.where(sieve)[0]
    print(f"Found {len(result)} primes")
    return result

@time_it
def find_wild_numbers_gpu(N, ps=None, wildity=2/3, batch_size=10**7):
    """
    Find all wild numbers up to N using GPU acceleration.

    A number is wild if all its prime factors are in ps.
    """
    print(f"Finding wild numbers up to {N:,} on GPU...")

    # Generate primes if needed
    if ps is None:
        num_primes = ceil(wildity * len(bin(N)))
        all_primes = primes_sieve_gpu(1000)
        ps = all_primes[:num_primes]
        print(f"Using {len(ps)} primes: {ps.tolist()}")

    ps_set = set(ps.tolist() if isinstance(ps, np.ndarray) else ps)
    ps_array = np.array(sorted(ps_set), dtype=np.int64)

    # Transfer primes to GPU
    ps_gpu = cp.array(ps_array, dtype=cp.int64)

    wild_numbers = []

    # Process in batches to manage memory
    for batch_start in range(1, N, batch_size):
        batch_end = min(batch_start + batch_size, N)
        batch_size_actual = batch_end - batch_start

        print(f"\nProcessing batch {batch_start:,} to {batch_end:,}...")

        # Create array of numbers to check
        numbers = cp.arange(batch_start, batch_end, dtype=cp.int64)
        is_wild = cp.ones(batch_size_actual, dtype=cp.bool_)

        # For each number, check if all prime factors are in ps
        # We'll do trial division on GPU
        for p in ps_array:
            # Divide out all factors of p
            temp = numbers.copy()
            while cp.any(temp % p == 0):
                temp = cp.where(temp % p == 0, temp // p, temp)
            numbers = temp

        # After dividing by all primes in ps, wild numbers should be reduced to 1
        is_wild = (numbers == 1)

        # Get wild numbers from this batch
        batch_wild_indices = cp.where(is_wild)[0]
        batch_wild = (cp.arange(batch_start, batch_end, dtype=cp.int64)[batch_wild_indices]).get()

        wild_numbers.extend(batch_wild.tolist())
        print(f"Found {len(batch_wild):,} wild numbers in this batch")
        print(f"Total wild numbers so far: {len(wild_numbers):,}")

    print(f"\nTotal wild numbers found: {len(wild_numbers):,}")
    print(f"Density: {len(wild_numbers)/N:.6f}")

    return np.array(wild_numbers, dtype=np.int64)

@time_it
def calculate_unique_sums_products_gpu(L, chunk_size=5000):
    """
    Calculate unique sums and products using GPU with memory-efficient chunking.

    For large L, we can't fit L×L in memory, so we process in chunks.
    """
    print(f"\nCalculating unique sums and products for {len(L):,} numbers...")

    n = len(L)

    # Monitor GPU memory
    mempool = cp.get_default_memory_pool()
    print(f"GPU memory before: {mempool.used_bytes() / 1e9:.2f} GB")

    # Transfer L to GPU once
    L_gpu = cp.array(L, dtype=cp.int64)

    # Use sets to track unique values (will do on CPU for efficiency)
    unique_sums = set()
    unique_products = set()

    # Calculate total chunks
    total_chunks = (n + chunk_size - 1) // chunk_size
    total_operations = total_chunks * total_chunks

    print(f"Processing {total_chunks} × {total_chunks} = {total_operations} chunk pairs...")
    print(f"Chunk size: {chunk_size}")

    with tqdm(total=total_operations, desc="Processing chunks") as pbar:
        for i in range(0, n, chunk_size):
            chunk_a_end = min(i + chunk_size, n)
            L_chunk_a = L_gpu[i:chunk_a_end]

            for j in range(0, n, chunk_size):
                chunk_b_end = min(j + chunk_size, n)
                L_chunk_b = L_gpu[j:chunk_b_end]

                # Compute outer sum and product on GPU
                # Shape will be (len(chunk_a), len(chunk_b))
                sums_chunk = cp.add.outer(L_chunk_a, L_chunk_b)
                products_chunk = cp.multiply.outer(L_chunk_a, L_chunk_b)

                # Flatten and get unique values for this chunk (on GPU)
                sums_flat = cp.unique(sums_chunk.ravel())
                products_flat = cp.unique(products_chunk.ravel())

                # Transfer to CPU and add to sets
                unique_sums.update(sums_flat.get().tolist())
                unique_products.update(products_flat.get().tolist())

                pbar.update(1)

                # Free GPU memory
                del sums_chunk, products_chunk, sums_flat, products_flat
                mempool.free_all_blocks()

            # Progress update every row of chunks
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
def run_experiment_gpu(wildity_values, N_values, chunk_size=5000):
    """
    Run Erdős–Szemerédi experiments on GPU.

    Args:
        wildity_values: List of wildity parameters
        N_values: List of N values to test
        chunk_size: Chunk size for pairwise operations (tune based on GPU memory)
    """
    print("=" * 60)
    device = cp.cuda.Device()
    device_props = cp.cuda.runtime.getDeviceProperties(device.id)
    mem_info = device.mem_info
    print(f"GPU Device: {device_props['name'].decode('utf-8')}")
    print(f"CUDA Compute Capability: {device.compute_capability}")
    print(f"Total GPU Memory: {mem_info[1] / 1e9:.2f} GB")
    print(f"Available GPU Memory: {mem_info[0] / 1e9:.2f} GB")
    print("=" * 60)

    results = []

    for w in wildity_values:
        for N in N_values:
            print(f"\n{'='*60}")
            print(f"Experiment: w={w}, N={N:,}")
            print(f"{'='*60}")

            start_time = time.time()

            # Find wild numbers
            wild_numbers = find_wild_numbers_gpu(N, wildity=w)

            # Calculate density
            density = len(wild_numbers) / N
            print(f"\nDensity: {density:.6f}")

            # Calculate s/m ratio if there are enough wild numbers
            if len(wild_numbers) > 1:
                s, m = calculate_unique_sums_products_gpu(wild_numbers, chunk_size=chunk_size)

                s_larger = s > m
                s_m_ratio = s/m if m > 0 else float('inf')

                # Erdős–Szemerédi bound check: max(s,m) / |L|^(2-eps)
                eps = 0.1
                max_ratio = max(s, m) / (len(wild_numbers) ** (2 - eps))

                print("\n" + "="*60)
                print("RESULTS:")
                print("s bigger" if s_larger else "m bigger")
                print(f"s/m ratio: {s_m_ratio:.6f}")
                print(f"max(s,m) / |L|^(2-{eps}): {max_ratio:.6f}")
                print("="*60)
            else:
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
                's': s if len(wild_numbers) > 1 else None,
                'm': m if len(wild_numbers) > 1 else None,
                's_m_ratio': s_m_ratio,
                'max_ratio': max_ratio,
                'time': total_time
            })

            # Clear GPU memory
            cp.get_default_memory_pool().free_all_blocks()

    return results

def save_results(results, filename="gpu_results.txt"):
    """Save results to file in human-readable format."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with open(filename, 'a') as f:
        f.write("\n" + "="*80 + "\n")
        f.write(f"GPU Erdős–Szemerédi Results - {timestamp}\n")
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

    # Also save as JSON for easy parsing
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

    print("Erdős–Szemerédi GPU Calculator")
    print("="*60)

    # Try to import config, fall back to defaults if not available
    try:
        from config import (WILDITY_VALUES, N_VALUES, CHUNK_SIZE,
                           WILD_BATCH_SIZE, EPSILON, SAVE_RESULTS, RESULTS_FILE)
        print("✓ Loaded configuration from config.py")
    except ImportError:
        print("⚠ config.py not found, using default values")
        WILDITY_VALUES = [2/5, 1/2, 3/5]
        N_VALUES = [2**n for n in range(10, 22)]
        CHUNK_SIZE = 10000
        WILD_BATCH_SIZE = 10**7
        EPSILON = 0.1
        SAVE_RESULTS = True
        RESULTS_FILE = "gpu_results.txt"

    print(f"\nConfiguration:")
    print(f"  Wildity values: {WILDITY_VALUES}")
    print(f"  N values: {[f'2^{int(np.log2(n))}' for n in N_VALUES]}")
    print(f"  Chunk size: {CHUNK_SIZE:,}")
    print(f"  Wild batch size: {WILD_BATCH_SIZE:,}")
    print()

    try:
        results = run_experiment_gpu(WILDITY_VALUES, N_VALUES, chunk_size=CHUNK_SIZE)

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

        # Save results to file
        if SAVE_RESULTS:
            save_results(results, RESULTS_FILE)

    except Exception as e:
        print(f"\nError during execution: {e}")
        import traceback
        traceback.print_exc()

        print("\nTroubleshooting:")
        print("1. Make sure CUDA toolkit is installed")
        print("2. Install CuPy: pip install cupy-cuda12x (or appropriate CUDA version)")
        print("3. Reduce chunk_size if running out of GPU memory")
        print("4. Check GPU availability with:")
        print("   python -c \"import cupy as cp; dev = cp.cuda.Device(); props = cp.cuda.runtime.getDeviceProperties(dev.id); print(props['name'].decode())\"")
        print("5. Verify CUDA version: nvidia-smi")

if __name__ == "__main__":
    main()
