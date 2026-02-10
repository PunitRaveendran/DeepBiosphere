"""
pipeline.py — DeepBiosphere Master Data Pipeline
=================================================
This is the orchestrator. It calls all the individual components in order
and produces the final processed dataset that Phase 2 (model training) needs.

RUN THIS FILE to execute the full Phase 1 pipeline.

WHAT IT PRODUCES:
  For each ASV in the filtered dataset, a row in the master embedding table:
    - 256 k-mer sequence features
    - Network features (degree, centrality, etc.)
    - 8 environmental niche features (normalized)
    - Guild label (if known) or "dark_matter"

  These become the INPUTS to the DeepBiosphere fusion model.
"""

import numpy as np
import pandas as pd
import networkx as nx
import os
import sys
import pickle
import json
from typing import Dict, Optional, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from config import (
    MIN_PREVALENCE, MIN_ABUNDANCE, MIN_SAMPLE_COUNT,
    KMER_SIZE, EDGE_THRESHOLD, EDGE_PVALUE, MIN_NODE_DEGREE,
    RANDOM_SEED, PROCESSED_DIR, FIGURES_DIR,
    SIM_N_SAMPLES, SIM_N_ASVS
)
from simulate import simulate_tara_oceans
from sequence_encoder import encode_all_sequences, analyze_kmer_matrix
from cooccurrence_network import (
    build_cooccurrence_network, extract_network_features
)
from environmental_encoder import (
    compute_asv_niche_vectors, preprocess_niche_vectors,
    compute_niche_breadth, identify_environmental_gradients
)


# ─────────────────────────────────────────────
# STEP 1: LOAD DATA
# ─────────────────────────────────────────────

def load_data(
    use_simulation: bool = True,
    n_samples: int = SIM_N_SAMPLES,
    n_asvs: int = SIM_N_ASVS,
    verbose: bool = True,
) -> Dict:
    """
    Load either real Tara Oceans data or simulated data.

    For Phase 1 development, we use simulation.
    When you have the real data downloaded, set use_simulation=False
    and point to the real files in config.py.
    """
    if use_simulation:
        if verbose:
            print("Using SIMULATED Tara Oceans data")
            print("(Set use_simulation=False once real data is downloaded)")
            print()
        return simulate_tara_oceans(n_samples=n_samples, n_asvs=n_asvs, verbose=verbose)
    else:
        # Load real data
        from config import ASV_TABLE_FILE, METADATA_FILE, FASTA_FILE
        if verbose:
            print("Loading REAL Tara Oceans data...")

        if not os.path.exists(ASV_TABLE_FILE):
            raise FileNotFoundError(
                f"ASV table not found at {ASV_TABLE_FILE}. "
                f"Run: python src/pipeline/download.py"
            )

        asv_table = pd.read_csv(ASV_TABLE_FILE, sep="\t", index_col=0)
        metadata  = pd.read_csv(METADATA_FILE,  sep="\t", index_col=0)

        # Parse FASTA sequences
        sequences = {}
        with open(FASTA_FILE) as f:
            current_id = None
            current_seq = []
            for line in f:
                if line.startswith(">"):
                    if current_id:
                        sequences[current_id] = "".join(current_seq)
                    current_id = line[1:].strip().split()[0]
                    current_seq = []
                else:
                    current_seq.append(line.strip())
            if current_id:
                sequences[current_id] = "".join(current_seq)

        return {
            "asv_table": asv_table,
            "metadata":  metadata,
            "sequences": sequences,
            "guild_labels": {},  # No ground truth for real data
        }


# ─────────────────────────────────────────────
# STEP 2: FILTER ASV TABLE
# ─────────────────────────────────────────────

def filter_asv_table(
    asv_table: pd.DataFrame,
    min_prevalence: float = MIN_PREVALENCE,
    min_abundance: float  = MIN_ABUNDANCE,
    min_sample_count: int = MIN_SAMPLE_COUNT,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Filter the ASV table to remove noise and rare taxa.

    THREE FILTERS APPLIED IN ORDER:

    Filter 1 — PREVALENCE: ASV must appear in >= min_prevalence fraction of samples
      WHY: An ASV seen in only 1/200 samples is likely a contaminant or error.
      THRESHOLD 5%: At Tara Oceans scale (200 samples), this means ≥10 samples.

    Filter 2 — ABUNDANCE: Mean relative abundance >= min_abundance
      WHY: Even prevalent ASVs can be so rare that their counts are dominated
      by sequencing noise. We keep ASVs with a meaningful average signal.
      THRESHOLD 1e-5: Very conservative — keeps all but the most vanishingly rare.

    Filter 3 — SAMPLE COUNT: Hard minimum of N samples
      WHY: Belt-and-suspenders. Ensures statistical stability for co-occurrence.
      With fewer than 5 sample observations, a co-occurrence correlation is meaningless.
    """
    n_before = asv_table.shape[1]

    if verbose:
        print(f"Filtering ASV table...")
        print(f"  Before: {asv_table.shape[0]} samples × {asv_table.shape[1]:,} ASVs")

    # Filter 1: Prevalence (fraction of samples where ASV is detected)
    prevalence = (asv_table > 0).mean(axis=0)  # fraction of samples with non-zero
    pass_prevalence = prevalence >= min_prevalence

    # Filter 2: Mean relative abundance
    mean_abundance = asv_table.mean(axis=0)
    pass_abundance = mean_abundance >= min_abundance

    # Filter 3: Hard sample count
    sample_count = (asv_table > 0).sum(axis=0)
    pass_count = sample_count >= min_sample_count

    # Apply all filters
    keep = pass_prevalence & pass_abundance & pass_count
    filtered = asv_table.loc[:, keep]

    n_after = filtered.shape[1]
    n_removed = n_before - n_after

    if verbose:
        print(f"  Passed prevalence filter (≥{min_prevalence:.0%}): {pass_prevalence.sum():,}")
        print(f"  Passed abundance filter (≥{min_abundance}): {pass_abundance.sum():,}")
        print(f"  Passed count filter (≥{min_sample_count} samples): {pass_count.sum():,}")
        print(f"  After all filters: {n_after:,} ASVs ({n_removed:,} removed, {n_removed/n_before:.0%})")

    return filtered


# ─────────────────────────────────────────────
# STEP 3: RE-NORMALIZE AFTER FILTERING
# ─────────────────────────────────────────────

def renormalize_table(asv_table: pd.DataFrame) -> pd.DataFrame:
    """
    After filtering, relative abundances no longer sum to 1.
    Renormalize so each sample sums to 1 again.

    WHY THIS MATTERS:
    If we removed 50% of ASVs and don't renormalize, the remaining
    ASVs look twice as abundant as they should, which would distort
    co-occurrence correlations.
    """
    row_sums = asv_table.sum(axis=1)
    row_sums[row_sums == 0] = 1  # avoid division by zero
    return asv_table.div(row_sums, axis=0)


# ─────────────────────────────────────────────
# MASTER PIPELINE
# ─────────────────────────────────────────────

def run_phase1_pipeline(
    use_simulation: bool = True,
    n_samples: int = SIM_N_SAMPLES,
    n_asvs: int = SIM_N_ASVS,
    save_outputs: bool = True,
    verbose: bool = True,
) -> Dict:
    """
    Run the complete Phase 1 data pipeline.

    Produces a unified dataset ready for Phase 2 model training.
    """
    print("\n" + "="*65)
    print("  DeepBiosphere Phase 1: Data Pipeline")
    print("="*65 + "\n")

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    # ── STEP 1: Load Data ─────────────────────────────────────────────────
    print("─" * 50)
    print("STEP 1: Loading data")
    print("─" * 50)
    raw_data = load_data(
        use_simulation=use_simulation,
        n_samples=n_samples,
        n_asvs=n_asvs,
        verbose=verbose,
    )
    asv_table   = raw_data["asv_table"]
    metadata    = raw_data["metadata"]
    sequences   = raw_data["sequences"]
    guild_labels = raw_data.get("guild_labels", {})

    # ── STEP 2: Filter ASV Table ──────────────────────────────────────────
    print("\n" + "─" * 50)
    print("STEP 2: Filtering ASV table")
    print("─" * 50)
    filtered_table = filter_asv_table(asv_table, verbose=verbose)
    filtered_table = renormalize_table(filtered_table)
    retained_asvs = filtered_table.columns.tolist()

    # Filter sequences and guild labels to match
    sequences_filtered = {asv: sequences[asv] for asv in retained_asvs if asv in sequences}
    guild_labels_filtered = {asv: guild_labels[asv] for asv in retained_asvs if asv in guild_labels}

    print(f"\n  Retained {len(retained_asvs):,} ASVs for downstream analysis")

    # ── STEP 3: Sequence Encoding ─────────────────────────────────────────
    print("\n" + "─" * 50)
    print("STEP 3: K-mer sequence encoding")
    print("─" * 50)
    kmer_matrix = encode_all_sequences(
        sequences_filtered,
        k=KMER_SIZE,
        verbose=verbose,
    )
    kmer_stats = analyze_kmer_matrix(kmer_matrix)
    print(f"  K-mer matrix: {kmer_matrix.shape}")
    print(f"  Zero-vector ASVs: {kmer_stats['n_zero_asvs']}")

    # ── STEP 4: Co-occurrence Network ─────────────────────────────────────
    print("\n" + "─" * 50)
    print("STEP 4: Building co-occurrence network")
    print("─" * 50)
    cooccurrence_graph, corr_matrix = build_cooccurrence_network(
        filtered_table,
        edge_threshold=EDGE_THRESHOLD,
        p_value_threshold=EDGE_PVALUE,
        min_node_degree=MIN_NODE_DEGREE,
        verbose=verbose,
    )
    network_features = extract_network_features(cooccurrence_graph)
    print(f"  Network features: {network_features.shape}")

    # ── STEP 5: Environmental Niche Vectors ───────────────────────────────
    print("\n" + "─" * 50)
    print("STEP 5: Computing environmental niche vectors")
    print("─" * 50)
    niche_vectors_raw = compute_asv_niche_vectors(
        filtered_table,
        metadata,
        verbose=verbose,
    )
    niche_vectors, env_scaler = preprocess_niche_vectors(
        niche_vectors_raw,
        verbose=verbose,
    )
    niche_breadth = compute_niche_breadth(niche_vectors)

    # ── STEP 6: Assemble Master Dataset ──────────────────────────────────
    print("\n" + "─" * 50)
    print("STEP 6: Assembling master dataset")
    print("─" * 50)

    # Align all DataFrames to the same set of ASVs
    # Some ASVs may have been dropped from the network (low degree)
    # We keep the union of all ASVs that passed the filtering step
    all_asvs = retained_asvs

    # Add prefix to column names to track which modality they came from
    kmer_matrix.columns = [f"seq_{c}" for c in kmer_matrix.columns]

    net_features_aligned = network_features.reindex(all_asvs).fillna(0)
    net_features_aligned.columns = [f"net_{c}" for c in net_features_aligned.columns]

    niche_aligned = niche_vectors.reindex(all_asvs).fillna(0)
    niche_aligned.columns = [f"env_{c}" for c in niche_aligned.columns]

    kmer_aligned = kmer_matrix.reindex(all_asvs).fillna(0)

    # Build guild label series
    guild_series = pd.Series(
        {asv: guild_labels_filtered.get(asv, "dark_matter") for asv in all_asvs},
        name="guild"
    )

    # Combine into master DataFrame
    master_df = pd.concat([kmer_aligned, net_features_aligned, niche_aligned], axis=1)
    master_df["guild"] = guild_series

    # Add flag for whether ASV is in the co-occurrence network
    master_df["in_network"] = master_df.index.isin(cooccurrence_graph.nodes())

    print(f"\n  Master dataset assembled:")
    print(f"  Shape: {master_df.shape}")
    print(f"  Sequence features:     {kmer_aligned.shape[1]}")
    print(f"  Network features:      {net_features_aligned.shape[1]}")
    print(f"  Environmental features:{niche_aligned.shape[1]}")
    print(f"  Total features:        {master_df.shape[1] - 2}")
    print(f"\n  Guild distribution:")
    guild_counts = master_df["guild"].value_counts()
    for guild, count in guild_counts.items():
        pct = count / len(master_df) * 100
        bar = "█" * int(pct / 2)
        print(f"    {guild:22s}: {count:5,} ({pct:4.1f}%) {bar}")

    # ── STEP 7: Save Outputs ──────────────────────────────────────────────
    if save_outputs:
        print("\n" + "─" * 50)
        print("STEP 7: Saving processed data")
        print("─" * 50)

        # Save main dataset
        out_path = os.path.join(PROCESSED_DIR, "master_dataset.csv")
        master_df.to_csv(out_path)
        print(f"  Master dataset → {out_path}")

        # Save co-occurrence graph
        graph_path = os.path.join(PROCESSED_DIR, "cooccurrence_graph.gpickle")
        with open(graph_path, "wb") as f:
            pickle.dump(cooccurrence_graph, f)
        print(f"  Co-occurrence graph → {graph_path}")

        # Save filtered ASV table (needed for Phase 2 training)
        asv_path = os.path.join(PROCESSED_DIR, "filtered_asv_table.csv")
        filtered_table.to_csv(asv_path)
        print(f"  Filtered ASV table → {asv_path}")

        # Save scaler (needed for inference on new samples)
        scaler_path = os.path.join(PROCESSED_DIR, "env_scaler.pkl")
        with open(scaler_path, "wb") as f:
            pickle.dump(env_scaler, f)
        print(f"  Environment scaler → {scaler_path}")

        # Save pipeline summary as JSON
        summary = {
            "n_samples":               int(asv_table.shape[0]),
            "n_asvs_raw":              int(asv_table.shape[1]),
            "n_asvs_filtered":         len(retained_asvs),
            "n_asvs_in_network":       int(cooccurrence_graph.number_of_nodes()),
            "n_edges_in_network":      int(cooccurrence_graph.number_of_edges()),
            "kmer_size":               KMER_SIZE,
            "sequence_features":       int(kmer_aligned.shape[1]),
            "network_features":        int(net_features_aligned.shape[1]),
            "environmental_features":  int(niche_aligned.shape[1]),
            "guild_distribution":      guild_counts.to_dict(),
            "dark_matter_fraction":    float(
                guild_counts.get("dark_matter", 0) / guild_counts.sum()
            ),
        }
        summary_path = os.path.join(PROCESSED_DIR, "pipeline_summary.json")
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"  Pipeline summary → {summary_path}")

    print("\n" + "="*65)
    print("  Phase 1 Pipeline COMPLETE")
    print("="*65)

    return {
        "master_df":            master_df,
        "filtered_table":       filtered_table,
        "cooccurrence_graph":   cooccurrence_graph,
        "kmer_matrix":          kmer_aligned,
        "network_features":     net_features_aligned,
        "niche_vectors":        niche_aligned,
        "guild_labels":         guild_labels_filtered,
        "env_scaler":           env_scaler,
        "metadata":             metadata,
    }


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    # Run with small simulation for testing
    results = run_phase1_pipeline(
        use_simulation=True,
        n_samples=100,   # Use 210 for full Tara scale
        n_asvs=500,      # Use 35000 for full Tara scale
        save_outputs=True,
        verbose=True,
    )

    print("\nSample of master dataset:")
    print(results["master_df"].head(3).to_string(max_cols=10))
    print(f"\nReady for Phase 2: Model Training")
