"""Numba's prange constructs a range but its class lacks an iterator annotation."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from builtins import range as prange
else:
    from numba import prange as prange
