"""
Configuration file for GPU Erdős–Szemerédi experiments
Edit these parameters to customize your runs
"""

# Experiment parameters
WILDITY_VALUES = [2/5, 1/2, 3/5]  # Controls size of prime set
                                   # Higher = more primes = denser wild numbers

# N values to test (range of numbers to search)
# Start small to test, then scale up
N_RANGE_START = 10  # 2^10 = 1024
N_RANGE_END = 22    # 2^22 = 4,194,304

# Uncomment below for larger experiments:
# N_RANGE_START = 15
# N_RANGE_END = 28  # 2^28 = 268M (will take a while!)

N_VALUES = [2**n for n in range(N_RANGE_START, N_RANGE_END)]

# GPU memory settings
# Chunk size for pairwise operations
# Larger = faster but more VRAM
# RTX 4090 (24GB): 10000-15000 is reasonable
# Reduce if you get OOM errors

CHUNK_SIZE = 10000

# Advanced: batch size for wild number finding
# Higher = faster but more VRAM during first phase
WILD_BATCH_SIZE = 10**7  # 10 million

# Erdős–Szemerédi bound parameter
# We check: max(s,m) / |L|^(2-epsilon)
EPSILON = 0.1

# Output settings
VERBOSE = True  # Print detailed progress
SAVE_RESULTS = True  # Save results to file
RESULTS_FILE = "gpu_results.txt"

# Custom prime sets (optional)
# If you want to use specific primes instead of auto-generated:
# CUSTOM_PRIMES = {
#     'small': [2, 3, 5, 7],
#     'medium': [2, 3, 5, 7, 11, 13, 17, 19, 23],
#     'large': None  # Use auto-generation
# }
CUSTOM_PRIMES = None

# Quick test mode (for debugging/testing)
QUICK_TEST = False
if QUICK_TEST:
    print("⚠️  QUICK TEST MODE ENABLED - Using small parameters")
    N_VALUES = [2**n for n in range(8, 12)]  # 2^8 to 2^11
    WILDITY_VALUES = [1/2]
    CHUNK_SIZE = 2000
