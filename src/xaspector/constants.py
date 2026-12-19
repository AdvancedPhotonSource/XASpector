"""Grids, metals and fixed settings shared by the model, the pipeline and the paper scripts."""
import numpy as np

METALS = ("Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu")

# XANES: the OmniXAS grid, 141 points spaced 0.25 eV from a per-metal start energy (eV).
XANES_POINTS = 141
XANES_START_EV = {"Ti": 4964.504, "V": 5464.097, "Cr": 5989.168, "Mn": 6537.886, "Fe": 7111.23, "Co": 7709.282,
                  "Ni": 8332.181, "Cu": 8983.173}


def xanes_energy(metal: str) -> np.ndarray:
    return np.linspace(XANES_START_EV[metal], XANES_START_EV[metal] + 35.0, XANES_POINTS)


# EXAFS: k^2 chi(k) on 240 points, k = 0.05 to 12 per angstrom.
K_GRID = np.round(0.05 * np.arange(1, 241), 10)

# Site representation: the absorber's per-atom blocks, their means over four spherical shells, and the shell counts.
SHELL_EDGES = (0.0, 3.0, 5.0, 7.0, 9.0)

# Radial distribution function: Gaussians on 0.5 to 9.0 angstrom in 0.02 angstrom steps.
RDF_GRID = np.round(0.5 + 0.02 * np.arange(426), 10)
RDF_WIDTH = 0.02          # standard deviation of each peak (the model); 0.25 is the broad control
RDF_RANGE = (0.5, 9.0)    # neighbours at r in (0.5, 9.0] angstrom
CLUSTER_RADIUS = 9.0
ELECTRONEGATIVITY_FILL = 1.7564197530864198  # mean Pauling electronegativity, for elements without one

# Readout network and training.
HIDDEN = (500, 500, 550)
LEARNING_RATE = 2.2819e-3
BATCH_SIZE = 32
MAX_EPOCHS = 1000
PATIENCE = 50
PCA_RANK = 256
PCA_SEED = 20260737
TARGET_LO, TARGET_HI = 0.1, 0.9
SEEDS = (42, 123, 2026)

# Reduced training set: per metal, the training sites of the first tenth of its training materials in this hash order.
TENTH_SALT, TENTH_FRACTION, MIN_TRAIN_SITES = "20261024-h2h:", 0.1, 50

# Statistics: relative error of mean test errors, 95% intervals from resampled test materials.
RESAMPLES, BOOTSTRAP_SEED = 10_000, 20261201
MARGIN_LOW, MARGIN_HIGH = -0.10, 1 / 0.9 - 1
