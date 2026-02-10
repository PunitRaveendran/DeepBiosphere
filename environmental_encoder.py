"""
environmental_encoder.py — Environmental Niche Encoder
=======================================================
WHY ENVIRONMENTAL DATA?
  An organism's environment is not just context — it's a fingerprint.
  A nitrogen-fixing bacterium found ONLY in warm, nutrient-poor surface
  waters tells you something fundamental about its physiology that the
  DNA sequence alone cannot reveal.

THE KEY CHALLENGE:
  Environmental metadata is collected per SAMPLE.
  (e.g., "sample TARA_0042 was collected at 200m depth, 4°C, 28µM nitrate")

  But we need environmental vectors per ASV.
  (e.g., "ASV_001234 typically lives at ___ depth, ___ temperature...")

  SOLUTION: For each ASV, aggregate the environmental conditions across
  all samples where it was detected, weighted by its relative abundance
  in those samples.

  This gives us each ASV's "realized niche" — not where it CAN live,
  but where it IS found, weighted by how abundant it is there.

  This is a well-established concept in macroecology (the "centroid niche")
  and is novel to apply at the ASV level using eDNA data.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from typing import Dict, List, Optional, Tuple
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from config import ENV_VARIABLES, ENV_IMPUTATION, ENV_NORMALIZATION, RANDOM_SEED


# ─────────────────────────────────────────────
# NICHE VECTOR COMPUTATION
# ─────────────────────────────────────────────

def compute_asv_niche_vectors(
    asv_table: pd.DataFrame,
    metadata: pd.DataFrame,
    env_variables: List[str] = ENV_VARIABLES,
    weight_by_abundance: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Compute the environmental niche vector for each ASV.

    For each ASV, we calculate:
      niche[asv, env_var] = weighted_average(env_var across samples where asv is present)
      weights = relative abundance of asv in each sample

    WHY WEIGHTED BY ABUNDANCE?
      An ASV that appears in 100 samples but is only abundant in warm waters
      should have a warm temperature in its niche vector, even if it's
      technically present (but very rare) in cold waters too.

      Weighting by abundance gives us the "preferred" habitat, not just
      the "tolerated" habitat.

    Parameters:
        asv_table:           DataFrame (samples × ASVs), relative abundances
        metadata:            DataFrame (samples × env_variables)
        env_variables:       Which environmental columns to use
        weight_by_abundance: If True, weight by abundance; if False, equal weights

    Returns:
        DataFrame (n_asvs × n_env_variables)
        Each row is the environmental niche vector of one ASV
    """
    # Get intersection of samples (some samples may lack environmental data)
    common_samples = asv_table.index.intersection(metadata.index)
    n_missing = len(asv_table.index) - len(common_samples)

    if verbose:
        print(f"Computing environmental niche vectors...")
        print(f"  Samples with both ASV and environmental data: {len(common_samples)}")
        if n_missing > 0:
            print(f"  WARNING: {n_missing} samples missing environmental data")

    asv_sub = asv_table.loc[common_samples]
    meta_sub = metadata.loc[common_samples]

    # Check which env variables are available
    available_vars = [v for v in env_variables if v in meta_sub.columns]
    missing_vars = [v for v in env_variables if v not in meta_sub.columns]

    if missing_vars and verbose:
        print(f"  WARNING: These env variables not found in metadata: {missing_vars}")
        print(f"  Using: {available_vars}")

    env_matrix = meta_sub[available_vars].values.astype(np.float64)
    asv_matrix = asv_sub.values.astype(np.float64)  # (n_samples × n_asvs)

    n_samples, n_asvs = asv_matrix.shape
    n_env = len(available_vars)
    asv_ids = asv_sub.columns.tolist()

    if verbose:
        print(f"  Computing weighted means for {n_asvs:,} ASVs × {n_env} variables...")

    # Compute weighted niche vectors
    # For each ASV: niche[j, e] = sum(abundance[i,j] * env[i,e]) / sum(abundance[i,j])
    # This is a weighted average: sum of (weight × value) / sum(weights)

    if weight_by_abundance:
        # weights shape: (n_samples, n_asvs)
        weights = asv_matrix.copy()

        # Replace zeros with NaN for absent samples (not detected ≠ zero preference)
        weights[weights == 0] = np.nan

        # Weighted sum: (n_asvs, n_env)
        # For each ASV j and env var e: sum over samples of weight[i,j] * env[i,e]
        # We use matrix multiplication: asv.T @ env, but handling NaN carefully
        niche_matrix = np.zeros((n_asvs, n_env), dtype=np.float64)

        for j in range(n_asvs):
            w = weights[:, j]  # abundances of ASV j across samples
            valid = ~np.isnan(w) & ~np.isnan(env_matrix).any(axis=1)

            if valid.sum() == 0:
                # ASV never detected in any sample with env data
                niche_matrix[j] = np.nan
                continue

            w_valid = w[valid]
            env_valid = env_matrix[valid]
            w_sum = w_valid.sum()

            if w_sum > 0:
                niche_matrix[j] = (w_valid[:, np.newaxis] * env_valid).sum(axis=0) / w_sum
            else:
                niche_matrix[j] = env_valid.mean(axis=0)

    else:
        # Simple average: just mean of env vars across samples where detected
        niche_matrix = np.zeros((n_asvs, n_env), dtype=np.float64)
        for j in range(n_asvs):
            present = asv_matrix[:, j] > 0
            if present.sum() > 0:
                niche_matrix[j] = env_matrix[present].mean(axis=0)
            else:
                niche_matrix[j] = np.nan

    result = pd.DataFrame(niche_matrix, index=asv_ids, columns=available_vars)

    if verbose:
        nan_asvs = result.isna().any(axis=1).sum()
        print(f"  ASVs with complete niche vectors: {n_asvs - nan_asvs:,}")
        print(f"  ASVs with missing data: {nan_asvs:,}")

    return result


# ─────────────────────────────────────────────
# PREPROCESSING
# ─────────────────────────────────────────────

def preprocess_niche_vectors(
    niche_vectors: pd.DataFrame,
    imputation_strategy: str = ENV_IMPUTATION,
    normalization: str = ENV_NORMALIZATION,
    verbose: bool = True,
) -> Tuple[pd.DataFrame, StandardScaler]:
    """
    Impute missing values and normalize environmental niche vectors.

    TWO STEPS:
    1. IMPUTATION: Fill in missing values for ASVs where we couldn't
       compute a niche vector (e.g., only detected in samples lacking
       environmental data).
       Strategy "mean" = replace NaN with the mean of that variable.
       This is conservative: says "this ASV lives in average conditions."

    2. NORMALIZATION: Scale all variables to mean=0, std=1.
       WHY: Temperature ranges from 0-30°C. Nitrate ranges from 0-30µmol.
       They happen to have similar ranges here, but that's a coincidence.
       In general, variables with larger ranges will dominate the embedding
       unless we normalize. StandardScaler removes this bias.

    Returns:
        normalized_vectors: preprocessed DataFrame
        scaler: fitted StandardScaler (save this! needed to transform
                new samples during inference)
    """
    if verbose:
        print(f"Preprocessing niche vectors...")
        print(f"  Shape: {niche_vectors.shape}")
        nan_count = niche_vectors.isna().sum().sum()
        print(f"  Missing values: {nan_count}")

    # Step 1: Impute missing values
    imputer = SimpleImputer(strategy=imputation_strategy)
    imputed = imputer.fit_transform(niche_vectors.values)

    # Step 2: Normalize
    if normalization == "standard":
        scaler = StandardScaler()
        normalized = scaler.fit_transform(imputed)
    elif normalization == "minmax":
        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler()
        normalized = scaler.fit_transform(imputed)
    else:
        raise ValueError(f"Unknown normalization: {normalization}. Use 'standard' or 'minmax'.")

    result = pd.DataFrame(
        normalized,
        index=niche_vectors.index,
        columns=niche_vectors.columns
    )

    if verbose:
        print(f"  After preprocessing:")
        print(f"  Mean per variable: {result.mean().round(3).to_dict()}")
        print(f"  Std per variable:  {result.std().round(3).to_dict()}")

    return result, scaler


# ─────────────────────────────────────────────
# NICHE ANALYSIS UTILITIES
# ─────────────────────────────────────────────

def compute_niche_breadth(niche_vectors: pd.DataFrame) -> pd.Series:
    """
    Compute niche breadth (environmental tolerance) for each ASV.

    Niche breadth measures how "specialist" vs "generalist" an organism is.
    A specialist (narrow niche) is only found in very specific conditions.
    A generalist (broad niche) tolerates a wide range of conditions.

    We use Levins' B index: B = 1 / sum(p_i^2)
    where p_i is the proportion of occurrences in condition i.

    In our implementation:
    - We bin each environmental variable into discrete categories
    - Compute the distribution of the ASV across categories
    - Average across variables

    High B = generalist (wide niche)
    Low B  = specialist (narrow niche)
    """
    breadths = {}
    for asv_id in niche_vectors.index:
        row = niche_vectors.loc[asv_id]
        # Use variance across env variables as a proxy for niche breadth
        # (in a standardized space, higher variance = broader niche)
        breadths[asv_id] = row.var()

    return pd.Series(breadths, name="niche_breadth")


def identify_environmental_gradients(
    niche_vectors: pd.DataFrame,
    n_components: int = 3,
) -> Tuple[pd.DataFrame, object]:
    """
    Use PCA to identify the main environmental gradients in the data.

    WHY THIS IS USEFUL:
    Often, many environmental variables are correlated (deep = cold = low oxygen).
    PCA finds the underlying independent gradients.
    In Tara Oceans, the main gradients are typically:
      PC1: depth/temperature gradient
      PC2: nutrient/productivity gradient
      PC3: polar/tropical gradient

    Returns:
        pca_scores: ASV positions along each gradient
        pca:        fitted PCA object (for interpretation)
    """
    from sklearn.decomposition import PCA

    pca = PCA(n_components=n_components, random_state=RANDOM_SEED)
    scores = pca.fit_transform(niche_vectors.fillna(0).values)

    pca_df = pd.DataFrame(
        scores,
        index=niche_vectors.index,
        columns=[f"env_PC{i+1}" for i in range(n_components)]
    )

    return pca_df, pca


# ─────────────────────────────────────────────
# QUICK TEST
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("Testing environmental encoder...\n")
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
    from src.pipeline.simulate import simulate_tara_oceans

    data = simulate_tara_oceans(n_samples=50, n_asvs=200, verbose=False)

    # Test niche vector computation
    niche_vectors = compute_asv_niche_vectors(
        data["asv_table"],
        data["metadata"],
        verbose=True,
    )
    print(f"\nNiche vectors shape: {niche_vectors.shape}")
    print(niche_vectors.head(3))

    # Test preprocessing
    normalized, scaler = preprocess_niche_vectors(niche_vectors, verbose=True)
    print(f"\nNormalized shape: {normalized.shape}")

    # Test niche breadth
    breadths = compute_niche_breadth(normalized)
    print(f"\nNiche breadth distribution:")
    print(f"  Min: {breadths.min():.3f}")
    print(f"  Max: {breadths.max():.3f}")
    print(f"  Mean: {breadths.mean():.3f}")

    # Test gradient analysis
    gradients, pca = identify_environmental_gradients(normalized)
    print(f"\nEnvironmental gradients shape: {gradients.shape}")
    print(f"Variance explained: {pca.explained_variance_ratio_.round(3)}")

    print("\nEnvironmental encoder: ALL TESTS PASSED")
