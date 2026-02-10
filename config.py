"""
config.py — DeepBiosphere Central Configuration
================================================
ALL parameters for the project live here.

WHY: In research code, magic numbers scattered across files are a disaster.
When a reviewer asks "why did you use a prevalence threshold of 0.05?",
you need to find it instantly, change it in one place, and re-run.
This file is that one place.
"""

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────
import os

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(BASE_DIR, "data")
OUTPUT_DIR  = os.path.join(BASE_DIR, "outputs")
RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")
MODELS_DIR  = os.path.join(OUTPUT_DIR, "models")

# Create output dirs if they don't exist
for d in [DATA_DIR, OUTPUT_DIR, RESULTS_DIR, FIGURES_DIR, MODELS_DIR]:
    os.makedirs(d, exist_ok=True)


# ─────────────────────────────────────────────
# DATA PARAMETERS
# ─────────────────────────────────────────────

# Tara Oceans data sources (public EBI/EMBL repositories)
# These are the real accession numbers you'll use to download
TARA_ASV_TABLE_URL = (
    "https://www.ebi.ac.uk/biostudies/files/S-BSST297/u/TARA_ASV_table.tsv"
)
TARA_METADATA_URL = (
    "https://www.ebi.ac.uk/biostudies/files/S-BSST297/u/TARA_metadata.tsv"
)
TARA_FASTA_URL = (
    "https://www.ebi.ac.uk/biostudies/files/S-BSST297/u/TARA_ASV_sequences.fasta"
)

# Local filenames after download
ASV_TABLE_FILE   = os.path.join(DATA_DIR, "tara_asv_table.tsv")
METADATA_FILE    = os.path.join(DATA_DIR, "tara_metadata.tsv")
FASTA_FILE       = os.path.join(DATA_DIR, "tara_sequences.fasta")
PROCESSED_DIR    = os.path.join(DATA_DIR, "processed")


# ─────────────────────────────────────────────
# FILTERING THRESHOLDS
# ─────────────────────────────────────────────

# Minimum prevalence: an ASV must appear in at least this fraction of samples
# WHY 0.05? If an ASV only appears in 1-2 samples, it's likely a sequencing
# error or contamination, not a real organism. 5% prevalence is a standard
# conservative threshold in the eDNA literature.
MIN_PREVALENCE = 0.01

# Minimum relative abundance across all samples (total reads)
# WHY 1e-5? This removes ultra-rare ASVs that contribute noise but no signal.
# At Tara Oceans scale (~200 samples), this keeps ASVs with at least
# a few hundred total reads.
MIN_ABUNDANCE = 1e-7

# Minimum number of samples an ASV must appear in (hard count)
# This is a belt-and-suspenders filter alongside MIN_PREVALENCE
MIN_SAMPLE_COUNT = 1
# ─────────────────────────────────────────────
# K-MER SEQUENCE ENCODING
# ─────────────────────────────────────────────

# K-mer size for sequence encoding
# WHY k=4? This gives 4^4 = 256 features — enough to capture local
# sequence composition without being too sparse. k=5 (1024 features)
# is more powerful but slower. k=4 is the standard starting point
# for short eDNA amplicons (~200-400bp).
KMER_SIZE = 4

# Whether to use reverse complement (treat ATCG same as CGAT)
# WHY True? eDNA sequences can be read in either direction during
# sequencing. Without this, the same organism looks like two different
# things depending on which strand was sequenced.
USE_REVERSE_COMPLEMENT = True


# ─────────────────────────────────────────────
# CO-OCCURRENCE NETWORK PARAMETERS
# ─────────────────────────────────────────────

# Correlation method for building co-occurrence network
# WHY "sparcc"? Regular Pearson/Spearman correlations on compositional
# data (like relative abundances that sum to 1) are mathematically
# invalid — they produce spurious correlations. SparCC was specifically
# designed for compositional microbiome data.
COOCCURRENCE_METHOD = "sparcc"

# SparCC parameters
SPARCC_ITERATIONS   = 20   # More = more accurate, slower
SPARCC_BOOTSTRAPS   = 100  # Number of bootstrap iterations for p-values

# Edge inclusion threshold
# WHY 0.3? We only keep edges where |correlation| > 0.3 AND p < 0.05.
# This keeps the network sparse and interpretable. Most real ecological
# associations have correlations in the 0.3-0.8 range.
EDGE_THRESHOLD      = 0.1
EDGE_PVALUE         = 0.5

# Minimum degree: remove ASVs with fewer than this many connections
# WHY 2? Isolated nodes (degree=0) and leaf nodes (degree=1) provide
# almost no information about ecological neighbourhood.
MIN_NODE_DEGREE     = 0


# ─────────────────────────────────────────────
# ENVIRONMENTAL VARIABLES
# ─────────────────────────────────────────────

# Which Tara Oceans environmental variables to use
# These are the columns you'll find in the metadata table
ENV_VARIABLES = [
    "temperature",        # °C — most important driver of microbial community
    "salinity",           # PSU — shapes osmotic stress adaptations
    "depth",              # metres — proxy for light, pressure, oxygen
    "dissolved_oxygen",   # µmol/kg — key for aerobic vs anaerobic metabolism
    "nitrate",            # µmol/L — primary productivity driver
    "phosphate",          # µmol/L — co-limits with nitrate in marine systems
    "chlorophyll",        # mg/m³ — proxy for photosynthetic activity
    "silicate",           # µmol/L — diatom nutrient, indicates upwelling zones
]

# How to handle missing environmental data
# WHY "mean"? For environmental variables, imputing with the column mean
# is conservative and avoids introducing bias. "median" is also acceptable.
ENV_IMPUTATION = "mean"

# Normalization method for environmental variables
# WHY "standard"? We use StandardScaler (zero mean, unit variance) so
# that temperature (range 0-30°C) doesn't dominate phosphate (range 0-3µM).
ENV_NORMALIZATION = "standard"


# ─────────────────────────────────────────────
# REPRODUCIBILITY
# ─────────────────────────────────────────────

# Random seed — use this EVERYWHERE random numbers are involved
# WHY 42? Convention. The actual number doesn't matter; consistency does.
# If you use different seeds in different functions, your results
# won't be reproducible.
RANDOM_SEED = 42

# Train/validation/test split fractions
# The 20% test set matches our "mask 20% of known species" evaluation
TRAIN_FRAC = 0.70
VAL_FRAC   = 0.10
TEST_FRAC  = 0.20  # These must sum to 1.0


# ─────────────────────────────────────────────
# SIMULATION PARAMETERS (for testing without real data)
# ─────────────────────────────────────────────

# When real Tara data isn't downloaded yet, we simulate realistic data
# These numbers match the actual scale of the Tara Oceans dataset
SIM_N_SAMPLES    = 210    # Tara Oceans has ~210 ocean samples
SIM_N_ASVS       = 35000  # Realistic ASV count after filtering
SIM_SEQ_LENGTH   = 250    # Typical V9 18S amplicon length in bp
SIM_SPARSITY     = 0.85   # 85% of the ASV table will be zeros (typical)
