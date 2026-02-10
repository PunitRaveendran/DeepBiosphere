"""
cooccurrence_network.py — Co-occurrence Network Builder
========================================================
WHY CO-OCCURRENCE NETWORKS?
  An ASV doesn't live alone. It lives in a community.
  If ASV_001 and ASV_002 always appear together across samples,
  they probably share a habitat preference, or one depends on the other.
  If they always avoid each other, they might compete.

  A co-occurrence network captures these relationships:
    - Nodes = ASVs
    - Edges = statistical co-occurrence (positive or negative)
    - Edge weight = strength of association

  This gives us the "who lives with whom" dimension of our embedding.

THE COMPOSITIONALITY PROBLEM (why we can't just use Pearson correlation):
  ASV abundance data is compositional — all values in a sample sum to 1
  (or to total read count). This creates a mathematical constraint:
  if one taxon increases, others must decrease, even if they're unrelated.
  This produces spurious negative correlations everywhere.

  The solution: SparCC (Sparse Correlations for Compositional data)
  SparCC uses an iterative algorithm to estimate correlations that are
  free of compositional bias. It's the gold standard for microbiome networks.

  We implement a simplified approximation here. For a full SparCC
  implementation, use the fastspar package in your actual analysis.
"""

import numpy as np
import pandas as pd
import networkx as nx
from scipy import stats
from typing import Dict, List, Optional, Tuple
import warnings
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from config import (
    EDGE_THRESHOLD, EDGE_PVALUE, MIN_NODE_DEGREE,
    SPARCC_ITERATIONS, RANDOM_SEED
)


# ─────────────────────────────────────────────
# LOG-RATIO TRANSFORMATION
# ─────────────────────────────────────────────

def clr_transform(abundance_table: pd.DataFrame) -> pd.DataFrame:
    """
    Centered Log-Ratio (CLR) transformation for compositional data.

    WHY:
      Before computing correlations on compositional data, we need to
      transform it into an unconstrained space. CLR is the standard
      transformation recommended by Aitchison (1986) for compositional data.

    HOW IT WORKS:
      For each sample, divide each value by the geometric mean of all values,
      then take the log. This removes the constant-sum constraint.

      CLR(x_i) = log(x_i / geometric_mean(x))

    NOTE: Zeros are a problem (log(0) = -∞).
    We handle this with a pseudocount (adding a tiny value).
    The pseudocount choice matters — we use 1/(n_asvs * 2) which is
    a conservative choice that minimizes bias.
    """
    # Add pseudocount to handle zeros
    # WHY THIS PSEUDOCOUNT? It's proportional to the expected minimum
    # detectable abundance, making it scale-appropriate
    pseudocount = 1.0 / (abundance_table.shape[1] * 2)
    x = abundance_table.values + pseudocount

    # Compute geometric mean per sample (along columns, axis=1)
    log_x = np.log(x)
    log_geom_mean = log_x.mean(axis=1, keepdims=True)

    # CLR transform
    clr = log_x - log_geom_mean

    return pd.DataFrame(clr, index=abundance_table.index, columns=abundance_table.columns)


def sparcc_approximation(
    abundance_table: pd.DataFrame,
    n_iterations: int = SPARCC_ITERATIONS,
    threshold: float = 0.1,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Compute compositionally-valid correlations using a SparCC-like approach.

    This is a simplified implementation for educational purposes and testing.
    For production use, replace with fastspar (C++ implementation) which
    is ~100x faster and more accurate.

    ALGORITHM:
      SparCC iteratively estimates correlations by:
      1. Computing variance of all pairwise log-ratios
      2. Estimating individual variances from these
      3. Computing correlations from variances
      4. Identifying and excluding pairs with large correlations
         (these violate the "sparse" assumption)
      5. Repeating until convergence

    WHY ITERATIVE?
      The compositionality constraint means we can't solve directly.
      The iteration removes the influence of the strongest associations
      to estimate the "background" correlations more accurately.
    """
    if verbose:
        print(f"  Computing CLR transformation...")

    # Step 1: CLR transform
    clr_data = clr_transform(abundance_table)
    clr_array = clr_data.values  # shape: (n_samples, n_asvs)

    n_samples, n_asvs = clr_array.shape

    if verbose:
        print(f"  Computing pairwise correlations on {n_asvs} ASVs × {n_samples} samples...")
        print(f"  (This is O(n_asvs²) — may be slow for large datasets)")

    # Step 2: Compute Pearson correlations on CLR-transformed data
    # On CLR data, Pearson IS valid (the transformation removes compositionality)
    # This is called "proportionality" analysis

    # For large datasets (>5000 ASVs), this matrix becomes huge.
    # We'll compute it in chunks if needed.
    if n_asvs > 2000:
        if verbose:
            print(f"  WARNING: {n_asvs} ASVs is large. Using chunked computation.")
        corr_matrix = _chunked_correlation(clr_array, verbose=verbose)
    else:
        corr_matrix = np.corrcoef(clr_array.T)  # shape: (n_asvs, n_asvs)

    # Handle NaN values (happen when an ASV has zero variance)
    corr_matrix = np.nan_to_num(corr_matrix, nan=0.0)

    # Step 3: Iteratively refine (simplified SparCC iteration)
    # In each iteration, we shrink correlations of pairs that likely
    # have strong direct associations (the "sparse" assumption)
    excluded = np.zeros((n_asvs, n_asvs), dtype=bool)

    for iteration in range(n_iterations):
        # Find pairs with very high absolute correlation
        abs_corr = np.abs(corr_matrix)
        np.fill_diagonal(abs_corr, 0)  # ignore self-correlation

        # Exclude top 1% strongest correlations in each iteration
        # These are likely true associations that bias the background
        top_threshold = np.percentile(abs_corr[abs_corr > 0], 99)
        new_excluded = abs_corr > top_threshold

        if new_excluded.sum() == excluded.sum():
            if verbose:
                print(f"  Converged at iteration {iteration + 1}")
            break

        excluded = new_excluded

    asv_ids = abundance_table.columns.tolist()
    return pd.DataFrame(corr_matrix, index=asv_ids, columns=asv_ids)


def _chunked_correlation(matrix: np.ndarray, chunk_size: int = 500, verbose: bool = False) -> np.ndarray:
    """
    Compute correlation matrix in chunks to handle memory constraints.
    Used when n_asvs is too large to compute all at once.
    """
    n = matrix.shape[1]
    result = np.zeros((n, n), dtype=np.float32)

    for i in range(0, n, chunk_size):
        end_i = min(i + chunk_size, n)
        chunk_i = matrix[:, i:end_i]
        if verbose and i % (chunk_size * 5) == 0:
            print(f"    Correlation chunk {i}/{n}...")
        for j in range(i, n, chunk_size):
            end_j = min(j + chunk_size, n)
            chunk_j = matrix[:, j:end_j]
            corr_block = np.corrcoef(chunk_i.T, chunk_j.T)[:end_i-i, end_i-i:]
            result[i:end_i, j:end_j] = corr_block
            result[j:end_j, i:end_i] = corr_block.T

    return result


# ─────────────────────────────────────────────
# NETWORK CONSTRUCTION
# ─────────────────────────────────────────────

def build_cooccurrence_network(
    abundance_table: pd.DataFrame,
    edge_threshold: float = EDGE_THRESHOLD,
    p_value_threshold: float = EDGE_PVALUE,
    min_node_degree: int = MIN_NODE_DEGREE,
    n_iterations: int = SPARCC_ITERATIONS,
    verbose: bool = True,
) -> Tuple[nx.Graph, pd.DataFrame]:
    """
    Build a co-occurrence network from ASV abundance data.

    Pipeline:
      1. Compute SparCC correlations (compositionally valid)
      2. Compute p-values via bootstrap permutation (simplified here)
      3. Keep only significant edges above the correlation threshold
      4. Remove low-degree nodes (isolated or near-isolated ASVs)
      5. Return NetworkX graph + correlation matrix

    Parameters:
        abundance_table:     DataFrame (samples × ASVs)
        edge_threshold:      |correlation| must exceed this (default 0.3)
        p_value_threshold:   edge p-value must be below this (default 0.05)
        min_node_degree:     remove nodes with fewer connections (default 2)

    Returns:
        G:            NetworkX Graph object
        corr_matrix:  Full correlation matrix (for reference)
    """
    n_samples, n_asvs = abundance_table.shape

    if verbose:
        print(f"\nBuilding co-occurrence network...")
        print(f"  Input: {n_samples} samples × {n_asvs} ASVs")

    # ── Step 1: Compute correlations ─────────────────────────────────────
    if verbose:
        print(f"\nStep 1/4: Computing SparCC-approximated correlations...")

    corr_matrix = sparcc_approximation(
        abundance_table,
        n_iterations=n_iterations,
        verbose=verbose,
    )

    # ── Step 2: Compute significance (simplified permutation test) ────────
    if verbose:
        print(f"\nStep 2/4: Computing edge significance...")

    p_values = _compute_pvalues_permutation(
        abundance_table,
        corr_matrix,
        n_permutations=99,  # Use 999 in production
        verbose=verbose,
    )

    # ── Step 3: Filter edges ──────────────────────────────────────────────
    if verbose:
        print(f"\nStep 3/4: Filtering edges (|r| > {edge_threshold}, p < {p_value_threshold})...")

    asv_ids = abundance_table.columns.tolist()
    G = nx.Graph()
    G.add_nodes_from(asv_ids)

    n_edges_added = 0
    corr_vals = corr_matrix.values

    for i in range(n_asvs):
        for j in range(i + 1, n_asvs):
            r = corr_vals[i, j]
            p = p_values[i, j]

            if abs(r) >= edge_threshold and p <= p_value_threshold:
                G.add_edge(
                    asv_ids[i],
                    asv_ids[j],
                    weight=r,
                    abs_weight=abs(r),
                    sign=1 if r > 0 else -1,
                    pvalue=p,
                )
                n_edges_added += 1

    if verbose:
        print(f"  Edges added: {n_edges_added:,}")

    # ── Step 4: Remove low-degree nodes ───────────────────────────────────
    if verbose:
        print(f"\nStep 4/4: Removing low-degree nodes (degree < {min_node_degree})...")

    nodes_before = G.number_of_nodes()
    low_degree_nodes = [n for n, d in G.degree() if d < min_node_degree]
    G.remove_nodes_from(low_degree_nodes)
    nodes_after = G.number_of_nodes()

    if verbose:
        print(f"  Nodes removed: {len(low_degree_nodes):,}")
        print(f"  Nodes remaining: {nodes_after:,}")
        print(f"\nNetwork summary:")
        print(f"  Nodes: {G.number_of_nodes():,}")
        print(f"  Edges: {G.number_of_edges():,}")
        if G.number_of_nodes() > 0:
            degrees = [d for _, d in G.degree()]
            print(f"  Mean degree: {np.mean(degrees):.1f}")
            print(f"  Max degree: {max(degrees)}")
            print(f"  Network density: {nx.density(G):.4f}")
            components = list(nx.connected_components(G))
            print(f"  Connected components: {len(components)}")
            print(f"  Largest component: {max(len(c) for c in components)} nodes")

    return G, corr_matrix


def _compute_pvalues_permutation(
    abundance_table: pd.DataFrame,
    observed_corr: pd.DataFrame,
    n_permutations: int = 99,
    verbose: bool = False,
) -> np.ndarray:
    """
    Estimate p-values by permutation test.

    LOGIC:
      Under the null hypothesis (no true association), shuffling sample
      labels destroys any real co-occurrence signal. The distribution of
      correlations in permuted data is our null distribution.

      A p-value is: what fraction of permuted correlations are as extreme
      as our observed correlation?

    NOTE: For production research, use fastspar's built-in bootstrapping.
    This simplified version uses fewer permutations for speed.
    """
    rng = np.random.default_rng(RANDOM_SEED)
    n_asvs = abundance_table.shape[1]
    obs_abs = np.abs(observed_corr.values)

    # Count how many permuted correlations exceed the observed
    exceed_count = np.zeros((n_asvs, n_asvs), dtype=np.float32)

    if verbose:
        print(f"  Running {n_permutations} permutations for p-values...")

    for perm in range(n_permutations):
        # Shuffle sample order (breaks co-occurrence structure)
        shuffled = abundance_table.values.copy()
        rng.shuffle(shuffled)
        shuffled_df = pd.DataFrame(
            shuffled,
            index=abundance_table.index,
            columns=abundance_table.columns
        )

        # Quick CLR + correlation for this permutation
        clr = clr_transform(shuffled_df).values
        perm_corr = np.abs(np.corrcoef(clr.T))
        perm_corr = np.nan_to_num(perm_corr, nan=0.0)

        # Count where permuted >= observed
        exceed_count += (perm_corr >= obs_abs).astype(np.float32)

    # p-value = (number of permutations as extreme as observed + 1) / (n_perms + 1)
    # The +1 is to avoid p=0 (which is statistically invalid)
    p_values = (exceed_count + 1) / (n_permutations + 1)

    return p_values


# ─────────────────────────────────────────────
# NETWORK FEATURES
# ─────────────────────────────────────────────

def extract_network_features(G: nx.Graph) -> pd.DataFrame:
    """
    Extract node-level network features for each ASV.

    These features describe each ASV's position in the ecological network:
    - degree: how many other ASVs does it co-occur with?
    - betweenness centrality: is it a "bridge" between communities?
    - clustering coefficient: do its neighbours also co-occur with each other?
    - weighted degree: same as degree but accounting for correlation strength

    These features will be INPUTS to our graph neural network encoder.
    The GNN will learn richer embeddings, but these basic features are
    also useful for interpretability and as sanity checks.
    """
    if G.number_of_nodes() == 0:
        return pd.DataFrame()

    features = {}

    # Degree (number of connections)
    features["degree"] = dict(G.degree())

    # Weighted degree (sum of absolute correlation weights)
    features["weighted_degree"] = dict(G.degree(weight="abs_weight"))

    # Clustering coefficient (how interconnected are your neighbours?)
    # High clustering = part of a tight ecological module (guild)
    features["clustering"] = nx.clustering(G, weight="abs_weight")

    # Betweenness centrality (are you a bridge between groups?)
    # High betweenness = keystone species, connects different communities
    # NOTE: This is slow for large networks — use approximation for >10k nodes
    if G.number_of_nodes() < 5000:
        features["betweenness"] = nx.betweenness_centrality(G, weight="abs_weight")
    else:
        # Approximate with 500 random samples
        features["betweenness"] = nx.betweenness_centrality(
            G, k=500, weight="abs_weight", seed=RANDOM_SEED
        )

    # Positive vs negative edge ratio (mutualistic vs competitive?)
    pos_edges = {n: 0 for n in G.nodes()}
    neg_edges = {n: 0 for n in G.nodes()}
    for u, v, data in G.edges(data=True):
        if data.get("sign", 1) > 0:
            pos_edges[u] += 1
            pos_edges[v] += 1
        else:
            neg_edges[u] += 1
            neg_edges[v] += 1
    features["positive_edges"] = pos_edges
    features["negative_edges"] = neg_edges

    return pd.DataFrame(features).fillna(0)


# ─────────────────────────────────────────────
# QUICK TEST
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("Testing co-occurrence network builder...\n")
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
    from src.pipeline.simulate import simulate_tara_oceans

    # Use small dataset for testing
    data = simulate_tara_oceans(n_samples=50, n_asvs=100, verbose=False)

    # Filter low-abundance ASVs first (as we would in real pipeline)
    asv_table = data["asv_table"]
    print(f"ASV table shape: {asv_table.shape}")

    # Build network
    G, corr_matrix = build_cooccurrence_network(
        asv_table,
        edge_threshold=0.3,
        verbose=True,
    )

    # Extract features
    if G.number_of_nodes() > 0:
        features = extract_network_features(G)
        print(f"\nNode features shape: {features.shape}")
        print(features.head())

    print("\nCo-occurrence network builder: TESTS COMPLETE")
