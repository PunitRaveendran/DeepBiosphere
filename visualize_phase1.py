"""
visualize_phase1.py — Phase 1 Data Exploration Visualizations
==============================================================
These plots answer the question: "Does our data preparation make sense?"

BEFORE building any model, you must visually inspect the data.
Every paper includes exploratory figures. This script generates them.

PLOTS PRODUCED:
  1. Guild distribution (do we have enough of each class?)
  2. Environmental PCA (do guilds separate in environmental space?)
  3. K-mer PCA (do guilds separate in sequence space?)
  4. Co-occurrence network visualization
  5. Data completeness summary
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from config import FIGURES_DIR, RANDOM_SEED
from pipeline import run_phase1_pipeline

# ─────────────────────────────────────────────
# COLOR SCHEME
# ─────────────────────────────────────────────
GUILD_COLORS = {
    "photosynthetic":   "#2ecc71",   # green  — sunlight energy
    "nitrogen_fixing":  "#3498db",   # blue   — atmospheric nitrogen
    "sulfur_oxidizing": "#e74c3c",   # red    — sulfur chemistry
    "heterotrophic":    "#f39c12",   # orange — organic matter consumers
    "chemoautotrophic": "#9b59b6",   # purple — chemical energy
    "dark_matter":      "#95a5a6",   # grey   — unknown
}

GUILD_MARKERS = {
    "photosynthetic":   "o",
    "nitrogen_fixing":  "s",
    "sulfur_oxidizing": "^",
    "heterotrophic":    "D",
    "chemoautotrophic": "P",
    "dark_matter":      ".",
}


def make_legend_handles(guilds_present):
    return [
        mpatches.Patch(
            color=GUILD_COLORS.get(g, "#cccccc"),
            label=g.replace("_", " ").title()
        )
        for g in guilds_present
    ]


# ─────────────────────────────────────────────
# MAIN VISUALIZATION
# ─────────────────────────────────────────────

def visualize_phase1(results: dict, save: bool = True):
    """Generate all Phase 1 diagnostic plots."""

    master_df    = results["master_df"]
    niche_vectors = results["niche_vectors"]
    kmer_matrix   = results["kmer_matrix"]
    G             = results["cooccurrence_graph"]
    metadata      = results["metadata"]

    guilds    = master_df["guild"]
    guild_list = guilds.value_counts().index.tolist()
    colors    = [GUILD_COLORS.get(g, "#cccccc") for g in guilds]

    fig = plt.figure(figsize=(20, 16))
    fig.suptitle(
        "DeepBiosphere — Phase 1 Data Pipeline Summary",
        fontsize=16, fontweight="bold", y=0.98
    )

    # ── Plot 1: Guild Distribution ────────────────────────────────────────
    ax1 = fig.add_subplot(3, 3, 1)
    guild_counts = guilds.value_counts()
    bar_colors = [GUILD_COLORS.get(g, "#cccccc") for g in guild_counts.index]
    bars = ax1.barh(
        [g.replace("_", " ").title() for g in guild_counts.index],
        guild_counts.values,
        color=bar_colors,
        edgecolor="white",
        linewidth=0.5,
    )
    for bar, val in zip(bars, guild_counts.values):
        ax1.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                 f'{val}', va='center', fontsize=9)
    ax1.set_xlabel("Number of ASVs")
    ax1.set_title("Guild Distribution\n(Dark matter = unknown function)", fontsize=10)
    ax1.set_xlim(0, guild_counts.max() * 1.15)
    ax1.spines[['top', 'right']].set_visible(False)

    # ── Plot 2: Environmental PCA ─────────────────────────────────────────
    ax2 = fig.add_subplot(3, 3, 2)
    env_vals = niche_vectors.values
    if env_vals.shape[0] > 1 and not np.isnan(env_vals).all():
        pca_env = PCA(n_components=2, random_state=RANDOM_SEED)
        env_pca = pca_env.fit_transform(np.nan_to_num(env_vals))

        for guild in guild_list:
            mask = guilds == guild
            if mask.sum() == 0:
                continue
            # Get indices for this guild
            guild_idx = np.where(guilds.values == guild)[0]
            # Only plot ASVs that are in niche_vectors index
            valid_idx = [i for i in guild_idx if i < len(env_pca)]
            if not valid_idx:
                continue
            ax2.scatter(
                env_pca[valid_idx, 0],
                env_pca[valid_idx, 1],
                c=GUILD_COLORS.get(guild, "#cccccc"),
                marker=GUILD_MARKERS.get(guild, "."),
                alpha=0.6 if guild != "dark_matter" else 0.2,
                s=20 if guild != "dark_matter" else 8,
                label=guild.replace("_", " ").title(),
            )
        ax2.set_xlabel(f"PC1 ({pca_env.explained_variance_ratio_[0]:.1%} var)")
        ax2.set_ylabel(f"PC2 ({pca_env.explained_variance_ratio_[1]:.1%} var)")
        ax2.set_title("Environmental Niche Space\n(Do guilds separate?)", fontsize=10)
        ax2.legend(fontsize=7, markerscale=1.5, framealpha=0.7)
        ax2.spines[['top', 'right']].set_visible(False)

    # ── Plot 3: Sequence (K-mer) PCA ──────────────────────────────────────
    ax3 = fig.add_subplot(3, 3, 3)
    kmer_vals = kmer_matrix.values
    if kmer_vals.shape[0] > 1:
        pca_seq = PCA(n_components=2, random_state=RANDOM_SEED)
        seq_pca = pca_seq.fit_transform(kmer_vals)

        for guild in guild_list:
            guild_idx = np.where(guilds.values == guild)[0]
            valid_idx = [i for i in guild_idx if i < len(seq_pca)]
            if not valid_idx:
                continue
            ax3.scatter(
                seq_pca[valid_idx, 0],
                seq_pca[valid_idx, 1],
                c=GUILD_COLORS.get(guild, "#cccccc"),
                marker=GUILD_MARKERS.get(guild, "."),
                alpha=0.6 if guild != "dark_matter" else 0.2,
                s=20 if guild != "dark_matter" else 8,
                label=guild.replace("_", " ").title(),
            )
        ax3.set_xlabel(f"PC1 ({pca_seq.explained_variance_ratio_[0]:.1%} var)")
        ax3.set_ylabel(f"PC2 ({pca_seq.explained_variance_ratio_[1]:.1%} var)")
        ax3.set_title("Sequence k-mer Space\n(Sequence similarity structure)", fontsize=10)
        ax3.legend(fontsize=7, markerscale=1.5, framealpha=0.7)
        ax3.spines[['top', 'right']].set_visible(False)

    # ── Plot 4: Environmental Variable Distributions ───────────────────────
    ax4 = fig.add_subplot(3, 3, 4)
    env_cols = [c.replace("env_", "") for c in niche_vectors.columns]
    env_means_by_guild = {}
    for guild in [g for g in guild_list if g != "dark_matter"]:
        mask = guilds == guild
        guild_asvs = master_df.index[mask]
        valid = guild_asvs.intersection(niche_vectors.index)
        if len(valid) > 0:
            env_means_by_guild[guild] = niche_vectors.loc[valid].mean()

    if env_means_by_guild:
        x = np.arange(len(env_cols))
        width = 0.8 / len(env_means_by_guild)
        for i, (guild, means) in enumerate(env_means_by_guild.items()):
            ax4.bar(
                x + i * width,
                means.values,
                width,
                label=guild.replace("_", " ").title(),
                color=GUILD_COLORS.get(guild, "#cccccc"),
                alpha=0.8,
            )
        ax4.set_xticks(x + width * len(env_means_by_guild) / 2)
        ax4.set_xticklabels(env_cols, rotation=45, ha='right', fontsize=8)
        ax4.axhline(0, color='black', linewidth=0.5, linestyle='--')
        ax4.set_ylabel("Normalized value (z-score)")
        ax4.set_title("Guild Environmental Preferences\n(z-scored; 0 = average ocean)", fontsize=10)
        ax4.legend(fontsize=7, framealpha=0.7)
        ax4.spines[['top', 'right']].set_visible(False)

    # ── Plot 5: Metadata environmental distributions ───────────────────────
    ax5 = fig.add_subplot(3, 3, 5)
    if "temperature" in metadata.columns and "depth" in metadata.columns:
        sc = ax5.scatter(
            metadata["temperature"],
            metadata["depth"],
            c=metadata.get("chlorophyll", pd.Series(np.ones(len(metadata)))),
            cmap="YlGn",
            alpha=0.7,
            s=30,
            edgecolors="grey",
            linewidth=0.3,
        )
        ax5.invert_yaxis()
        ax5.set_xlabel("Temperature (°C)")
        ax5.set_ylabel("Depth (m)")
        ax5.set_title("Sample Distribution\n(color = chlorophyll)", fontsize=10)
        plt.colorbar(sc, ax=ax5, label="Chlorophyll", shrink=0.8)
        ax5.spines[['top', 'right']].set_visible(False)

    # ── Plot 6: Co-occurrence network ─────────────────────────────────────
    ax6 = fig.add_subplot(3, 3, 6)
    if G.number_of_nodes() > 0:
        import networkx as nx
        pos = nx.spring_layout(G, seed=RANDOM_SEED, k=2)
        node_colors = []
        for node in G.nodes():
            guild = guilds.get(node, "dark_matter")
            node_colors.append(GUILD_COLORS.get(guild, "#95a5a6"))

        edge_colors = ["#e74c3c" if G[u][v].get("sign", 1) < 0 else "#2ecc71"
                       for u, v in G.edges()]
        edge_weights = [abs(G[u][v].get("weight", 0.3)) * 2 for u, v in G.edges()]

        nx.draw_networkx(
            G, pos=pos, ax=ax6,
            node_color=node_colors,
            edge_color=edge_colors,
            width=edge_weights,
            node_size=200,
            font_size=6,
            with_labels=True,
        )
        ax6.set_title(
            f"Co-occurrence Network\n({G.number_of_nodes()} nodes, {G.number_of_edges()} edges)\n"
            f"Green=positive, Red=negative",
            fontsize=10
        )
    else:
        ax6.text(0.5, 0.5, "Network is empty\n(try lowering EDGE_THRESHOLD\nor EDGE_PVALUE in config.py)",
                 ha='center', va='center', transform=ax6.transAxes,
                 fontsize=10, color='grey')
        ax6.set_title("Co-occurrence Network", fontsize=10)
    ax6.axis("off")

    # ── Plot 7: Sparsity heatmap (subsample) ──────────────────────────────
    ax7 = fig.add_subplot(3, 3, 7)
    filtered_table = results["filtered_table"]
    n_show = min(50, filtered_table.shape[0])
    m_show = min(80, filtered_table.shape[1])
    subsample = filtered_table.iloc[:n_show, :m_show]
    presence = (subsample > 0).astype(int)

    im = ax7.imshow(presence, aspect="auto", cmap="Blues", interpolation="none")
    ax7.set_xlabel(f"ASVs (first {m_show})")
    ax7.set_ylabel(f"Samples (first {n_show})")
    ax7.set_title(
        f"ASV Presence/Absence\nSparsity: {(filtered_table == 0).values.mean():.0%}",
        fontsize=10
    )
    ax7.set_xticks([])
    ax7.set_yticks([])

    # ── Plot 8: Feature variance (which features carry signal?) ───────────
    ax8 = fig.add_subplot(3, 3, 8)
    feature_cols = [c for c in master_df.columns if c.startswith(("seq_", "net_", "env_"))]
    if feature_cols:
        variances = master_df[feature_cols].var()
        seq_var = variances[[c for c in variances.index if c.startswith("seq_")]].values
        net_var = variances[[c for c in variances.index if c.startswith("net_")]].values
        env_var = variances[[c for c in variances.index if c.startswith("env_")]].values

        modality_vars = [seq_var.mean(), net_var.mean() if len(net_var) > 0 else 0,
                         env_var.mean()]
        modality_names = ["Sequence\n(k-mer)", "Network\n(graph)", "Environment\n(niche)"]
        modality_colors = ["#3498db", "#e67e22", "#2ecc71"]

        bars = ax8.bar(modality_names, modality_vars, color=modality_colors,
                       edgecolor="white", linewidth=0.5, alpha=0.85)
        for bar, val in zip(bars, modality_vars):
            ax8.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0001,
                     f'{val:.4f}', ha='center', va='bottom', fontsize=9)
        ax8.set_ylabel("Mean feature variance")
        ax8.set_title("Feature Signal Strength\n(Higher = more informative)", fontsize=10)
        ax8.spines[['top', 'right']].set_visible(False)

    # ── Plot 9: Pipeline summary stats ────────────────────────────────────
    ax9 = fig.add_subplot(3, 3, 9)
    ax9.axis("off")

    n_asvs_total   = master_df.shape[0]
    n_dark_matter  = (guilds == "dark_matter").sum()
    n_known        = n_asvs_total - n_dark_matter
    n_in_network   = master_df["in_network"].sum()
    n_seq_features = len([c for c in master_df.columns if c.startswith("seq_")])
    n_env_features = len([c for c in master_df.columns if c.startswith("env_")])
    n_net_features = len([c for c in master_df.columns if c.startswith("net_")])

    summary_text = f"""
PIPELINE SUMMARY
━━━━━━━━━━━━━━━━━━━━━━━━━━

Dataset
  Total ASVs:          {n_asvs_total:,}
  Known function:      {n_known:,} ({n_known/n_asvs_total:.0%})
  Dark matter:         {n_dark_matter:,} ({n_dark_matter/n_asvs_total:.0%})
  In co-occ network:   {n_in_network:,}

Features per ASV
  Sequence (k-mer):    {n_seq_features}
  Network (graph):     {n_net_features}
  Environment (niche): {n_env_features}
  Total:               {n_seq_features + n_env_features + n_net_features}

Ready for Phase 2:
  Model Training ✓
    """
    ax9.text(0.05, 0.95, summary_text, transform=ax9.transAxes,
             fontsize=9, verticalalignment='top',
             fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='#ecf0f1', alpha=0.8))

    plt.tight_layout()

    if save:
        out_path = os.path.join(FIGURES_DIR, "phase1_summary.png")
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"\nFigure saved to: {out_path}")
        return out_path
    else:
        plt.show()
        return None


if __name__ == "__main__":
    print("Running Phase 1 pipeline and generating visualizations...\n")
    results = run_phase1_pipeline(
        use_simulation=True,
        n_samples=150,
        n_asvs=800,
        save_outputs=True,
        verbose=False,
    )
    fig_path = visualize_phase1(results, save=True)
    print(f"Done! Open {fig_path} to see the summary.")
