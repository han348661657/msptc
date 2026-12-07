"""Shared Paper A storage grids. Not hashed into the annual model fingerprint.

COARSE_STORAGE_HOURS is the current 103-case / Table 2 / five-level root grid.
RANKING_STORAGE_HOURS is the accepted candidate set for WP3 ranking, roots and
A-layer cost re-optimisation. Do not switch the annual matrix to the 1 h grid
until segment-count roots (WP2) are closed.
"""

COARSE_STORAGE_HOURS = [0, 3, 6, 9, 12]
RANKING_STORAGE_HOURS = list(range(13))
REPORTED_AXIAL_SEGMENTS = 16
