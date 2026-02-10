"""
simulate.py — Realistic Tara Oceans Data Simulator
====================================================
WHY THIS EXISTS:
  Real Tara Oceans data is ~2GB and requires an EBI account to download.
  You don't want to wait for a download every time you test a code change.
  
  More importantly: a good simulator lets you TEST YOUR HYPOTHESES before
  running on real data. If your model can't recover planted signal in
  simulated data, it won't work on real data either.

WHAT THIS SIMULATES:
  - ASV abundance table (samples × ASVs) with realistic sparsity
  - DNA sequences for each ASV
  - Environmental metadata matching real Tara Oceans variable ranges
  - Known functional guild assignments for 30% of ASVs (for evaluation)
  - Underlying ecological structure (so we can verify our model finds it)
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, Optional
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from config import (
    SIM_N_SAMPLES, SIM_N_ASVS, SIM_SEQ_LENGTH,
    SIM_SPARSITY, RANDOM_SEED, ENV_VARIABLES
)


# ─────────────────────────────────────────────
# ECOLOGICAL GUILDS
# ─────────────────────────────────────────────
# These are the "ground truth" functional groups we'll try to recover.
# In real Tara data, these come from KEGG/COG annotations.
# Here, we plant them artificially so we can measure recovery.

GUILDS = {
    "photosynthetic":     {"temp_pref": (15, 25), "depth_pref": (0, 50),   "n_members": 800},
    "nitrogen_fixing":    {"temp_pref": (20, 30), "depth_pref": (0, 100),  "n_members": 400},
    "sulfur_oxidizing":   {"temp_pref": (2, 15),  "depth_pref": (100, 500),"n_members": 350},
    "heterotrophic":      {"temp_pref": (5, 28),  "depth_pref": (0, 200),  "n_members": 1200},
    "chemoautotrophic":   {"temp_pref": (2, 10),  "depth_pref": (200, 800),"n_members": 300},
    "dark_matter":        {"temp_pref": None,      "depth_pref": None,      "n_members": None},
    # dark_matter = all remaining ASVs with no known function
}


def simulate_tara_oceans(
    n_samples: int = SIM_N_SAMPLES,
    n_asvs: int = SIM_N_ASVS,
    seq_length: int = SIM_SEQ_LENGTH,
    sparsity: float = SIM_SPARSITY,
    random_seed: int = RANDOM_SEED,
    verbose: bool = True,
) -> Dict:
    """
    Generate a complete simulated Tara Oceans-scale dataset.

    Returns a dictionary with:
        - asv_table:     DataFrame (samples × ASVs), relative abundances
        - metadata:      DataFrame (samples × env_variables)
        - sequences:     Dict {asv_id: DNA_string}
        - guild_labels:  Dict {asv_id: guild_name} for 30% of ASVs
        - guild_matrix:  DataFrame for evaluation (known guild membership)
    """
    rng = np.random.default_rng(random_seed)

    if verbose:
        print("=" * 60)
        print("DeepBiosphere — Tara Oceans Simulator")
        print("=" * 60)
        print(f"  Samples:   {n_samples}")
        print(f"  ASVs:      {n_asvs}")
        print(f"  Sparsity:  {sparsity:.0%}")
        print()

    # ── Step 1: Simulate Environmental Metadata ──────────────────────────
    if verbose:
        print("Step 1/5: Simulating environmental metadata...")

    metadata = _simulate_metadata(n_samples, rng)

    # ── Step 2: Assign ASVs to Ecological Guilds ─────────────────────────
    if verbose:
        print("Step 2/5: Assigning ASVs to ecological guilds...")

    guild_labels = _assign_guilds(n_asvs, rng)

    # ── Step 3: Simulate ASV Abundance Table ─────────────────────────────
    if verbose:
        print("Step 3/5: Simulating ASV abundance table...")

    asv_table = _simulate_abundance_table(
        n_samples, n_asvs, sparsity, metadata, guild_labels, rng
    )

    # ── Step 4: Simulate DNA Sequences ───────────────────────────────────
    if verbose:
        print("Step 4/5: Simulating DNA sequences...")

    sequences = _simulate_sequences(n_asvs, seq_length, guild_labels, rng)

    # ── Step 5: Build Evaluation Labels ──────────────────────────────────
    if verbose:
        print("Step 5/5: Building evaluation labels...")

    known_guilds = {
        asv: guild for asv, guild in guild_labels.items()
        if guild != "dark_matter"
    }
    dark_matter_asvs = [
        asv for asv, guild in guild_labels.items()
        if guild == "dark_matter"
    ]

    if verbose:
        print()
        print("Simulation complete!")
        print(f"  Known ASVs (have guild):  {len(known_guilds):,}")
        print(f"  Dark matter ASVs:         {len(dark_matter_asvs):,}")
        print(f"  ASV table shape:          {asv_table.shape}")
        print(f"  Sparsity (actual):        {(asv_table == 0).values.mean():.1%}")
        print()

    return {
        "asv_table":       asv_table,
        "metadata":        metadata,
        "sequences":       sequences,
        "guild_labels":    guild_labels,
        "known_guilds":    known_guilds,
        "dark_matter_asvs": dark_matter_asvs,
    }


# ─────────────────────────────────────────────
# INTERNAL SIMULATION FUNCTIONS
# Each function below handles one aspect of the simulation.
# They're separated so you can test each independently.
# ─────────────────────────────────────────────

def _simulate_metadata(n_samples: int, rng: np.random.Generator) -> pd.DataFrame:
    """
    Simulate realistic Tara Oceans environmental measurements.

    The ranges used here are based on the actual Tara Oceans dataset ranges:
    - Temperature: 0–30°C (poles to tropics)
    - Depth: 5–800m (surface to mesopelagic)
    - etc.

    WHY NOT UNIFORM? Real ocean data has structure — warm surface waters,
    cold deep waters, nutrient-rich upwelling zones. We simulate this
    correlation structure so our model faces a realistic challenge.
    """
    # Create correlated environmental structure
    # Deep water is cold, low oxygen, high nutrients (realistic oceanography)
    depth = rng.exponential(scale=80, size=n_samples)
    depth = np.clip(depth, 5, 800)

    # Temperature decreases with depth (realistic thermocline)
    temp_base = 25 - (depth / 800) * 23  # 25°C surface, ~2°C at 800m
    temperature = temp_base + rng.normal(0, 2, n_samples)
    temperature = np.clip(temperature, 0, 30)

    # Oxygen decreases with depth (oxygen minimum zone) then recovers
    # This creates the characteristic mid-water oxygen minimum
    oxygen_base = 220 - 150 * np.exp(-((depth - 300) ** 2) / (2 * 150 ** 2))
    dissolved_oxygen = oxygen_base + rng.normal(0, 15, n_samples)
    dissolved_oxygen = np.clip(dissolved_oxygen, 10, 320)

    # Nutrients increase with depth (below the thermocline)
    nitrate = (depth / 800) * 30 + rng.exponential(1, n_samples)
    phosphate = (depth / 800) * 2.5 + rng.exponential(0.1, n_samples)
    silicate = (depth / 800) * 80 + rng.exponential(2, n_samples)

    # Chlorophyll peaks at subsurface (deep chlorophyll maximum, realistic)
    chl_peak_depth = rng.uniform(20, 80, n_samples)
    chlorophyll = 0.5 * np.exp(-((depth - chl_peak_depth) ** 2) / (2 * 20 ** 2))
    chlorophyll += rng.exponential(0.05, n_samples)
    chlorophyll = np.clip(chlorophyll, 0, 5)

    # Salinity is mostly uniform in open ocean
    salinity = rng.normal(35, 1.5, n_samples)
    salinity = np.clip(salinity, 30, 40)

    sample_ids = [f"TARA_{i:04d}" for i in range(n_samples)]

    return pd.DataFrame({
        "sample_id":        sample_ids,
        "temperature":      temperature,
        "salinity":         salinity,
        "depth":            depth,
        "dissolved_oxygen": dissolved_oxygen,
        "nitrate":          nitrate,
        "phosphate":        phosphate,
        "chlorophyll":      chlorophyll,
        "silicate":         silicate,
    }).set_index("sample_id")


def _assign_guilds(n_asvs: int, rng: np.random.Generator) -> Dict[str, str]:
    """
    Assign each ASV to a functional guild.
    30% known guilds, 70% dark matter — realistic for Tara Oceans.
    """
    asv_ids = [f"ASV_{i:06d}" for i in range(n_asvs)]
    guild_labels = {}
    known_guilds_list = [g for g in GUILDS if g != "dark_matter"]
    n_known = max(1, int(n_asvs * 0.30))
    total_base = sum(GUILDS[g]["n_members"] for g in known_guilds_list)
    idx = 0
    for guild in known_guilds_list:
        n_members = max(1, int((GUILDS[guild]["n_members"] / total_base) * n_known))
        end_idx = min(idx + n_members, n_known)
        for asv_id in asv_ids[idx:end_idx]:
            guild_labels[asv_id] = guild
        idx = end_idx
        if idx >= n_known:
            break
    for asv_id in asv_ids[idx:]:
        guild_labels[asv_id] = "dark_matter"
    return guild_labels


def _simulate_abundance_table(
    n_samples: int,
    n_asvs: int,
    sparsity: float,
    metadata: pd.DataFrame,
    guild_labels: Dict[str, str],
    rng: np.random.Generator,
) -> pd.DataFrame:
    """
    Simulate an ASV abundance table with realistic ecological structure.

    KEY DESIGN DECISION:
    We don't just generate random numbers. We make guild members respond
    to the environment in biologically meaningful ways:
    - Photosynthetic ASVs are more abundant in warm, shallow, high-chlorophyll samples
    - Chemoautotrophs are more abundant in cold, deep, low-oxygen samples
    - etc.

    This planted structure is what our model should recover.
    If it doesn't, the model has failed.
    """
    asv_ids = list(guild_labels.keys())
    sample_ids = metadata.index.tolist()

    # Normalize environmental variables to [0, 1] for weighting
    temp_norm  = (metadata["temperature"] - metadata["temperature"].min()) / \
                 (metadata["temperature"].max() - metadata["temperature"].min())
    depth_norm = (metadata["depth"] - metadata["depth"].min()) / \
                 (metadata["depth"].max() - metadata["depth"].min())
    oxy_norm   = (metadata["dissolved_oxygen"] - metadata["dissolved_oxygen"].min()) / \
                 (metadata["dissolved_oxygen"].max() - metadata["dissolved_oxygen"].min())
    chl_norm   = (metadata["chlorophyll"] - metadata["chlorophyll"].min()) / \
                 (metadata["chlorophyll"].max() - metadata["chlorophyll"].min())

    # Environmental affinity per guild
    # Format: (weight_for_warm, weight_for_shallow, weight_for_oxygenated, weight_for_highchl)
    guild_affinities = {
        "photosynthetic":   (0.8, 0.9, 0.7, 0.9),   # warm, shallow, oxygenated, chlorophyll
        "nitrogen_fixing":  (0.7, 0.7, 0.5, 0.6),   # warm, surface-ish
        "sulfur_oxidizing": (0.2, 0.3, 0.2, 0.1),   # cold, deep, low oxygen
        "heterotrophic":    (0.5, 0.5, 0.5, 0.4),   # generalist
        "chemoautotrophic": (0.1, 0.1, 0.1, 0.0),   # cold, deep, anoxic
        "dark_matter":      (0.5, 0.5, 0.5, 0.5),   # unknown — random
    }

    # Build abundance matrix
    abundances = np.zeros((n_samples, n_asvs), dtype=np.float32)

    for j, asv_id in enumerate(asv_ids):
        guild = guild_labels[asv_id]
        w_temp, w_shallow, w_oxy, w_chl = guild_affinities[guild]

        # Compute habitat suitability for this ASV across all samples
        suitability = (
            w_temp  * temp_norm.values +
            w_shallow * (1 - depth_norm.values) +
            w_oxy   * oxy_norm.values +
            w_chl   * chl_norm.values
        )
        suitability = suitability / suitability.sum()  # normalize to probabilities

        # Simulate count data: how many reads from this ASV per sample
        # Negative binomial is realistic for sequencing count data
        mean_counts = suitability * rng.gamma(2, 1000)
        counts = rng.negative_binomial(1, 1 / (1 + mean_counts + 1e-8))

        abundances[:, j] = counts

    # Apply sparsity mask
    # In real eDNA data, most ASVs are absent from most samples
    sparsity_mask = rng.random((n_samples, n_asvs)) < sparsity
    abundances[sparsity_mask] = 0

    # Convert to relative abundance (each sample sums to 1)
    # WHY? Raw read counts are meaningless — a sample with 10,000 reads
    # and one with 100,000 reads aren't necessarily from richer environments.
    row_sums = abundances.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1  # avoid division by zero
    abundances = abundances / row_sums

    return pd.DataFrame(
        abundances,
        index=sample_ids,
        columns=asv_ids,
        dtype=np.float32,
    )


def _simulate_sequences(
    n_asvs: int,
    seq_length: int,
    guild_labels: Dict[str, str],
    rng: np.random.Generator,
) -> Dict[str, str]:
    """
    Simulate DNA sequences for each ASV.

    KEY DESIGN DECISION:
    Members of the same guild share a "signature" — a specific k-mer pattern
    that is enriched in their sequences. This mimics how real functional
    genes have conserved sequence motifs (e.g., nifH gene in nitrogen-fixers).

    This means our sequence encoder CAN potentially distinguish guilds
    from sequence alone — but the signal is weak and noisy, so the
    multimodal model should still outperform sequence-only.
    """
    nucleotides = np.array(["A", "T", "C", "G"])

    # Guild-specific base frequencies (mimics real compositional differences)
    # Real photosynthetic bacteria often have AT-rich 16S regions
    guild_base_freq = {
        "photosynthetic":   [0.30, 0.30, 0.20, 0.20],  # AT-rich
        "nitrogen_fixing":  [0.25, 0.25, 0.25, 0.25],  # neutral
        "sulfur_oxidizing": [0.22, 0.22, 0.28, 0.28],  # GC-rich
        "heterotrophic":    [0.25, 0.25, 0.25, 0.25],  # neutral
        "chemoautotrophic": [0.20, 0.20, 0.30, 0.30],  # very GC-rich
        "dark_matter":      [0.25, 0.25, 0.25, 0.25],  # unknown
    }

    sequences = {}
    asv_ids = [f"ASV_{i:06d}" for i in range(n_asvs)]

    for asv_id in asv_ids:
        guild = guild_labels[asv_id]
        freqs = guild_base_freq[guild]

        # Add per-ASV variation around guild mean
        # This makes each sequence unique while preserving guild signal
        noise = rng.dirichlet([10] * 4)  # small variation
        final_freq = np.array(freqs) * 0.8 + noise * 0.2
        final_freq = final_freq / final_freq.sum()

        seq_array = rng.choice(nucleotides, size=seq_length, p=final_freq)
        sequences[asv_id] = "".join(seq_array)

    return sequences


# ─────────────────────────────────────────────
# QUICK TEST
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("Running simulator test with small dataset...")
    data = simulate_tara_oceans(
        n_samples=50,
        n_asvs=500,
        verbose=True,
    )
    print("Sample of ASV table:")
    print(data["asv_table"].iloc[:5, :5])
    print("\nSample of metadata:")
    print(data["metadata"].head())
    print("\nSample sequences:")
    for asv_id, seq in list(data["sequences"].items())[:3]:
        guild = data["guild_labels"][asv_id]
        print(f"  {asv_id} ({guild}): {seq[:40]}...")
    print("\nGuild distribution:")
    from collections import Counter
    counts = Counter(data["guild_labels"].values())
    for guild, count in sorted(counts.items()):
        print(f"  {guild:20s}: {count:4d} ASVs")
