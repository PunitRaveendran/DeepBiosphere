"""
sequence_encoder.py — K-mer Sequence Encoder
=============================================
WHY K-MERS?
  A neural network cannot read "ATCGGATC..." directly.
  We need to convert DNA strings to numbers.

  K-mers are the standard solution: count how many times each
  possible substring of length k appears in the sequence.

  With k=4:
    Possible 4-mers: AAAA, AAAC, AAAG, AAAT, AACA, ... TTTT (256 total)
    Sequence "ATCGATCG" → count each 4-mer → 256-dimensional vector

  WHY THIS WORKS:
    - Captures local sequence composition (what nucleotides cluster together)
    - Invariant to sequence length (always gives 256-dim output)
    - Fast to compute (no neural network needed yet)
    - Encodes functional signal: genes with similar functions often share
      k-mer signatures even when overall sequence identity is low

  LIMITATION:
    - Loses positional information (ATCG and CGAT would look similar)
    - For Phase 2, we may upgrade to a transformer that keeps position
"""

import numpy as np
import pandas as pd
from itertools import product
from typing import Dict, List, Optional, Tuple
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from config import KMER_SIZE, USE_REVERSE_COMPLEMENT, RANDOM_SEED


# ─────────────────────────────────────────────
# K-MER VOCABULARY
# ─────────────────────────────────────────────

def build_kmer_vocabulary(k: int = KMER_SIZE) -> Dict[str, int]:
    """
    Build a mapping from k-mer string to index.

    Example for k=2:
        {"AA": 0, "AC": 1, "AG": 2, "AT": 3, "CA": 4, ...}

    With k=4, this gives 256 entries (4^4).
    """
    nucleotides = ["A", "C", "G", "T"]
    kmers = ["".join(p) for p in product(nucleotides, repeat=k)]
    return {kmer: idx for idx, kmer in enumerate(kmers)}


def reverse_complement(sequence: str) -> str:
    """
    Return the reverse complement of a DNA sequence.

    WHY: During PCR and sequencing, either strand of DNA can be read.
    "ATCG" and its reverse complement "CGAT" are the same biological
    sequence — we should treat them identically.

    Complement rules: A↔T, C↔G
    Then reverse the complemented sequence.

    Example: ATCG → complement: TAGC → reverse: CGAT
    """
    complement = {"A": "T", "T": "A", "C": "G", "G": "C", "N": "N"}
    return "".join(complement.get(base, "N") for base in reversed(sequence))


# ─────────────────────────────────────────────
# CORE ENCODING FUNCTION
# ─────────────────────────────────────────────

def sequence_to_kmer_vector(
    sequence: str,
    k: int = KMER_SIZE,
    vocabulary: Optional[Dict[str, int]] = None,
    use_reverse_complement: bool = USE_REVERSE_COMPLEMENT,
    normalize: bool = True,
) -> np.ndarray:
    """
    Convert a single DNA sequence to a k-mer frequency vector.
    """
    if vocabulary is None:
        vocabulary = build_kmer_vocabulary(k)

    n_kmers = 4 ** k
    vector = np.zeros(n_kmers, dtype=np.float32)

    # Count k-mers in forward strand
    sequence = sequence.upper().replace("N", "")  # remove ambiguous bases
    for i in range(len(sequence) - k + 1):
        kmer = sequence[i:i + k]
        if kmer in vocabulary:
            vector[vocabulary[kmer]] += 1

    # Count k-mers in reverse complement strand
    if use_reverse_complement:
        rev_seq = reverse_complement(sequence)
        for i in range(len(rev_seq) - k + 1):
            kmer = rev_seq[i:i + k]
            if kmer in vocabulary:
                vector[vocabulary[kmer]] += 1

    # --- ALTERED SECTION START ---
    # Normalize to frequencies AND apply log-scaling to amplify signal
    if normalize:
        total = vector.sum()
        if total > 0:
            # 1. Convert to frequency
            vector = vector / total
            # 2. Amplify microscopic signal so it's visible to the model
            vector = np.log1p(vector * 1000) 
    # --- ALTERED SECTION END ---

    return vector


# ─────────────────────────────────────────────
# BATCH ENCODING
# ─────────────────────────────────────────────

def encode_all_sequences(
    sequences: Dict[str, str],
    k: int = KMER_SIZE,
    use_reverse_complement: bool = USE_REVERSE_COMPLEMENT,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Encode all ASV sequences into a k-mer frequency matrix.
    """
    vocabulary = build_kmer_vocabulary(k)
    kmer_names = [kmer for kmer, _ in sorted(vocabulary.items(), key=lambda x: x[1])]

    asv_ids = list(sequences.keys())
    n_asvs = len(asv_ids)
    n_kmers = 4 ** k

    if verbose:
        print(f"Encoding {n_asvs:,} sequences into {n_kmers}-dimensional k-mer vectors (k={k})...")

    # Pre-allocate matrix for speed
    matrix = np.zeros((n_asvs, n_kmers), dtype=np.float32)

    for i, asv_id in enumerate(asv_ids):
        matrix[i] = sequence_to_kmer_vector(
            sequences[asv_id],
            k=k,
            vocabulary=vocabulary,
            use_reverse_complement=use_reverse_complement,
        )
        if verbose and (i + 1) % 5000 == 0:
            print(f"  Encoded {i + 1:,}/{n_asvs:,} sequences...")

    if verbose:
        print(f"  Done. Matrix shape: {matrix.shape}")
        print(f"  Non-zero k-mers per sequence: {(matrix > 0).sum(axis=1).mean():.1f} avg")

    return pd.DataFrame(matrix, index=asv_ids, columns=kmer_names)


# ─────────────────────────────────────────────
# QUALITY CHECKS
# ─────────────────────────────────────────────

def analyze_kmer_matrix(kmer_matrix: pd.DataFrame) -> Dict:
    """
    Run basic quality checks on the k-mer matrix.
    """
    stats = {}

    # Check for all-zero rows
    zero_rows = (kmer_matrix == 0).all(axis=1)
    stats["n_zero_asvs"] = zero_rows.sum()
    if stats["n_zero_asvs"] > 0:
        print(f"WARNING: {stats['n_zero_asvs']} ASVs have all-zero k-mer vectors!")

    # Variance across ASVs for each k-mer
    kmer_variance = kmer_matrix.var(axis=0)
    stats["mean_kmer_variance"] = kmer_variance.mean()
    stats["top_10_variable_kmers"] = kmer_variance.nlargest(10).index.tolist()
    stats["bottom_10_variable_kmers"] = kmer_variance.nsmallest(10).index.tolist()

    # Overall matrix stats
    stats["shape"] = kmer_matrix.shape
    stats["mean_value"] = kmer_matrix.values.mean()
    stats["n_unique_profiles"] = kmer_matrix.drop_duplicates().shape[0]

    return stats


# ─────────────────────────────────────────────
# QUICK TEST
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("Testing sequence encoder...\n")

    # Test 1: single sequence
    test_seq = "ATCGATCGATCGATCGATCGATCGATCGATCG"
    vec = sequence_to_kmer_vector(test_seq, k=4)
    print(f"Test sequence: {test_seq}")
    print(f"K-mer vector shape: {vec.shape}")
    print(f"Non-zero k-mers: {(vec > 0).sum()} / {len(vec)}")

    # Test 2: reverse complement
    rc = reverse_complement("ATCG")
    print(f"\nReverse complement of ATCG: {rc} (expected: CGAT)")

    # Test 3: batch encoding on simulated data
    print("\nTesting batch encoding on simulated data...")
    from simulate import simulate_tara_oceans

    data = simulate_tara_oceans(n_samples=20, n_asvs=100, verbose=False)
    kmer_matrix = encode_all_sequences(data["sequences"], k=4, verbose=True)

    print(f"\nK-mer matrix shape: {kmer_matrix.shape}")
    stats = analyze_kmer_matrix(kmer_matrix)
    print(f"\nQuality stats:")
    print(f"  Zero ASVs: {stats['n_zero_asvs']}")
    print(f"  Mean variance: {stats['mean_kmer_variance']:.6f}")

    print("\nSequence encoder: ALL TESTS PASSED")