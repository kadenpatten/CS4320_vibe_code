"""
Seed ranges for simulated games. Game i of a split uses seed
SPLIT_SEED + i, so the splits never share a board.

Seed 0 (the default of simulate.py) was used during development for the
solver comparison; it's kept out of every split below.
"""

TRAIN_SEED = 1_000_000
VALIDATION_SEED = 2_000_000
TEST_SEED = 3_000_000

# Games per split are far below the gap between split seeds.
MAX_GAMES_PER_SPLIT = 999_999

SPLITS = {
    "train": TRAIN_SEED,
    "validation": VALIDATION_SEED,
    "test": TEST_SEED,
}
