import os

# settings.py
# This file contains all user-configurable parameters for the simulation pipeline.

# --- Directory Paths ---
RAW_MASKS_DIR = "./raw_masks"
FINAL_BRAINS_DIR = "./final_brains"
PSF_KERNEL_DIR = "./psf_kernel"

# --- Visualization Flags ---
# Separate visualization flags for each processing step
VISUALIZE_MASKS = False
VISUALIZE_PHYSICAL_MAPS = False
VISUALIZE_SIMULATION = False
VISUALIZE_KSPACE = False

# --- Data Shape & Processing Parameters ---
# The initial raw shape of the downloaded discrete masks
INITIAL_SHAPE = (181, 217, 181)
# Number of slices to average
SLICE_AVERAGING = 5
# Final target shape after cropping, averaging, and padding
TARGET_SHAPE = (36, 320, 320)
# Final zero-padded spatial format required by fastMRI (H, W)
FASTMRI_PADDING_SHAPE = (640, 320)

# --- Optional Pipeline Steps ---
# If True, subject 00 will be downloaded and processed to extract the PSF kernel.
EXTRACT_PSF_KERNEL = False
PSF_KERNEL_SIZE = 5
PSF_EPSILON = 1e-4

# --- BrainWeb Subjects ---
SUBJECTS = [4, 5, 6, 18, 20, 38, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54]
# Provide a specific subject ID here to run a single subject, or None to run all SUBJECTS.
SINGLE_SUBJECT = None

# --- Acquisition Protocol Ranges ---
# Parameters will be uniformly randomized within these ranges to ensure stochastic generation.
TARGET_CONTRASTS = ['T1', 'T1PRE', 'T2', 'FLAIR']

PROTOCOLS = {
    "T1": {
        "TR_RANGE": (300.0, 600.0),
        "TE_RANGE": (8.0, 15.0),
        "ALPHA_RANGE": (120.0, 160.0)
    },
    "T2": {
        "TR_RANGE": (4000.0, 8000.0),
        "TE_RANGE": (80.0, 120.0),
        "ALPHA_RANGE": (140.0, 170.0)
    },
    "FLAIR": {
        "TR_RANGE": (8000.0, 10000.0),
        "TE_RANGE": (80.0, 120.0),
        "ALPHA_RANGE": (140.0, 160.0)
    },
    "T1PRE": {
        "TR_RANGE": (200.0, 400.0),
        "TE_RANGE": (2.0, 8.0),
        "ALPHA_RANGE": (80.0, 120.0)
    }
}
