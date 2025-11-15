import numpy as np
from math import ceil, log, sqrt
import time
from tqdm import tqdm
import numba
from numba import jit, prange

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
def primes_sieve(n):
    """Generate primes up to n using Sieve of Eratosthenes."""
    print(f"Generating primes up to {n}...")
    sieve = np.ones(n + 1, dtype=np.bool_)
    sieve[0:2] = False
    
    # Show progress for marking non-primes
    for i in tqdm(range(2, int(sqrt(n)) + 1), desc="Sieving primes"):
        if sieve[i]:
            sieve[i*i::i] = False
    
    result = np.where(sieve)[0].tolist()
    print(f"Found {len(result)} primes")
    return result

@time_it
def precompute_spf(limit):
    """Precompute smallest prime factor for each number up to limit."""
    print(f"Precomputing smallest prime factors up to {limit}...")
    
    # Initialize: Each number is its own smallest prime factor
    spf = np.arange(limit + 1, dtype=np.int32)
    spf[0] = spf[1] = 0  # 0 and 1 are not prime
    
    # For each potential prime with progress bar
    for i in tqdm(range(2, int(sqrt(limit)) + 1), desc="Building SPF table"):
        # If i is still its own smallest prime factor, it's prime
        if spf[i] == i:
            # Mark all multiples with this prime as their spf
            spf[i*i::i] = i
    
    print("SPF table completed")
    return spf

@jit(nopython=True)
def get_factors_with_spf(n, spf):
    """Get prime factors using precomputed SPF table (JIT optimized)."""
    factors = []
    
    while n > 1:
        factor = spf[n]
        if len(factors) == 0 or factors[-1] != factor:
            factors.append(factor)
        n //= factor
    
    return factors

def is_wild(n, ps_set, spf, spf_limit, primes_list):
    """Check if a number is wild (has all prime factors in ps_set)."""
    # Special case for 1
    if n == 1:
        return True
        
    # Get prime factors using SPF table for small numbers
    if n <= spf_limit:
        factors = get_factors_with_spf(n, spf)
    else:
        # For larger numbers, use trial division with primes list
        factors = []
        temp_n = n
        
        for p in primes_list:
            if p * p > temp_n:
                break
                
            if temp_n % p == 0:
                factors.append(p)
                while temp_n % p == 0:
                    temp_n //= p
        
        if temp_n > 1:
            factors.append(temp_n)
    
    # Check if all factors are in our prime set
    return all(f in ps_set for f in factors)

@jit(nopython=True, parallel=True)
def process_batch_numba(start, end, result_array, spf, spf_limit, primes_array):
    """Process a batch of numbers with Numba optimization."""
    # This is just a placeholder - Numba will need special handling for set operations
    # In a full implementation, we'd need to work with arrays instead of sets
    pass

@time_it
def find_wild_numbers_optimized(N, ps=None, wildity=2/3, batch_size=10**6):
    """Find all wild numbers using high-performance sequential processing."""
    print(f"Finding wild numbers up to {N} with optimized sequential processing...")
    
    # Generate primes if needed
    if ps is None:
        num_primes = ceil(wildity * len(bin(N)))
        ps = primes_sieve(1000)[:num_primes]
        print("ps =", ps)
    
    ps_set = set(ps)
    primes_list = sorted(ps)
    
    # Precompute SPF for better performance
    spf_limit = min(N, 10**6)
    spf = precompute_spf(spf_limit)
    
    # Caching helps dramatically
    wild_cache = {1: True}  # 1 is always wild
    
    def is_wild_cached(n):
        """Check if n is wild with caching."""
        if n in wild_cache:
            return wild_cache[n]
        
        result = is_wild(n, ps_set, spf, spf_limit, primes_list)
        wild_cache[n] = result
        return result
    
    # Process in batches for better memory efficiency
    wild_numbers = []
    for batch_start in range(1, N, batch_size):
        batch_end = min(batch_start + batch_size, N)
        
        # Process this batch with progress bar
        batch_wild = []
        with tqdm(total=batch_end-batch_start, desc=f"Batch {batch_start}-{batch_end}") as pbar:
            for i in range(batch_start, batch_end):
                if is_wild_cached(i):
                    batch_wild.append(i)
                pbar.update(1)
        
        wild_numbers.extend(batch_wild)
        print(f"Batch {batch_start}-{batch_end} complete: found {len(batch_wild)} wild numbers")
        print(f"Wild numbers found so far: {len(wild_numbers)}")
    
    print(f"Total wild numbers found: {len(wild_numbers)}")
    return wild_numbers

@time_it
def calculate_unique_values(L):
    """Calculate unique sums and products with batch processing."""
    print(f"Calculating unique sums and products for {len(L):,} numbers...")
    
    l_len = len(L)
    
    # For small lists, use numpy
    if l_len <= 5000:
        print("Using vectorized NumPy operations")
        
        print("Calculating sums...")
        sum_combinations = np.add.outer(L, L).flatten()
        s = len(np.unique(sum_combinations))
        print(f"Found {s:,} unique sums")
        
        print("Calculating products...")
        product_combinations = np.multiply.outer(L, L).flatten()
        m = len(np.unique(product_combinations))
        print(f"Found {m:,} unique products")
    else:
        # For larger lists, use sets with batch processing
        print("Using batch processing for large list")
        unique_sums = set()
        unique_products = set()
        batch_size = 1000
        
        # Create list of batch pairs to process
        batch_pairs = []
        for i in range(0, l_len, batch_size):
            for j in range(i, l_len, batch_size):  # Start from i to avoid duplicates
                batch_a_end = min(i + batch_size, l_len)
                batch_b_end = min(j + batch_size, l_len)
                batch_pairs.append((i, batch_a_end, j, batch_b_end))
        
        print(f"Processing {len(batch_pairs):,} batch pairs...")
        for idx, (i, a_end, j, b_end) in enumerate(tqdm(batch_pairs, desc="Processing batch pairs")):
            batch_a = L[i:a_end]
            batch_b = L[j:b_end]
            
            # Process this batch pair
            for idx_a, a in enumerate(batch_a):
                # Start from idx_a if processing same batch to avoid duplicates
                start_idx = idx_a if i == j else 0
                
                for b in batch_b[start_idx:]:
                    unique_sums.add(a + b)
                    unique_products.add(a * b)
            
            # Print progress periodically
            if (idx + 1) % 10 == 0 or idx == len(batch_pairs) - 1:
                print(f"Processed {idx+1}/{len(batch_pairs)} batch pairs")
                print(f"Current unique sums: {len(unique_sums):,}, products: {len(unique_products):,}")
        
        s = len(unique_sums)
        m = len(unique_products)
        print(f"Found {s:,} unique sums and {m:,} unique products")
    
    return s, m

@time_it
def run_experiment(wildity_values, N_values):
    """Run experiment with optimized sequential processing."""
    results = []
    
    for w in wildity_values:
        for N in N_values:
            print(f"\n{'='*50}")
            print(f"Experiment: w={w}, N={N:,}")
            print(f"{'='*50}")
            
            # Time measurement
            start_time = time.time()
            
            # Find wild numbers
            wild_numbers = find_wild_numbers_optimized(N, wildity=w)
            
            # Calculate density
            density = len(wild_numbers) / N
            print(f"Wild numbers found: {len(wild_numbers):,}")
            print(f"Density: {density:.6f}")
            
            # Calculate s/m ratio if there are enough wild numbers
            if len(wild_numbers) > 1:
                s, m = calculate_unique_values(wild_numbers)
                
                s_larger = s > m
                s_m_ratio = s/m if m > 0 else float('inf')
                max_ratio = max(s, m)/(len(wild_numbers)**(2-0.1))
                
                print("s bigger" if s_larger else "m bigger")
                print(f"s/m: {s_m_ratio:.6f}")
                print(f"ratio: {max_ratio:.6f}")
            else:
                s_m_ratio = None
                max_ratio = None
                print("Too few wild numbers for analysis")
            
            end_time = time.time()
            total_time = end_time - start_time
            
            print(f"\nExperiment took {total_time:.2f} seconds total")
            
            # Record results
            results.append({
                'w': w,
                'N': N,
                'density': density,
                's_m_ratio': s_m_ratio,
                'max_ratio': max_ratio,
                'time': total_time
            })
    
    return results

if __name__ == "__main__":
    # Example usage
    wildity_values = [2/5, 1/2, 3/5]
    N_values = [2 ** n for n in range(5, 26)] # One of our biggest results yet - 32 to 33,554,332! 
    
    print("Running experiment with high-performance sequential processing...")
    
    try:
        # Try to use Numba for JIT compilation
        print("Attempting to use Numba JIT compilation...")
        # Continue with the experiment
        results = run_experiment(wildity_values, N_values)
    except Exception as e:
        print(f"Error with Numba optimization: {e}")
        print("Falling back to standard implementation...")
        # If Numba fails, could fall back to standard version
        # from MinimalWildML import run_experiment as run_minimal
        # results = run_minimal(wildity_values, N_values)
    
    # Print results summary
    print("\n=== RESULTS SUMMARY ===")
    for r in results:
        # print(f"w={r['w']}, N={r['N']:,}, density={r['density']:.6f}, " +
        #       f"ratio={r['max_ratio']:.6f if r['max_ratio'] else 'N/A'}, " +
        #       f"time={r['time']:.2f}s")
        print(f"w={r['w']:.2f}, N={r['N']:,}, density={r['density']:.6f}, " +
                f"ratio={r['max_ratio']:.6f}, " +
                f"time={r['time']:.2f}s")