"""Signed distance on the obstacle mask, in metres.

Positive values are clearance in free space. Negative values are depth inside
a blocked cell. The field is constant with respect to the mask; a later
bilinear sample is what gives path coordinates a gradient, including inside a
blocked region where the binary mask is flat.
"""

from __future__ import annotations

import contextlib
import io

import numpy as np

_SCIPY_EDT: bool | None = None


def _edt_1d(values: np.ndarray) -> np.ndarray:
    """Squared Euclidean distance transform along one row of sites.

    ``values[q] == 0`` at a site and a large number elsewhere. The result is
    the squared distance to the nearest site, plus that site's stored value.
    """
    count = int(values.shape[0])
    if count == 0:
        return values.copy()
    sites = np.zeros(count, dtype=np.int32)
    bounds = np.empty(count + 1, dtype=np.float64)
    bounds[0] = -np.inf
    bounds[1] = np.inf
    sites[0] = 0
    right = 0
    for index in range(1, count):
        previous = int(sites[right])
        split = ((values[index] + index * index) - (values[previous] + previous * previous)) / (2.0 * index - 2.0 * previous)
        while split <= bounds[right]:
            right -= 1
            previous = int(sites[right])
            split = ((values[index] + index * index) - (values[previous] + previous * previous)) / (2.0 * index - 2.0 * previous)
        right += 1
        sites[right] = index
        bounds[right] = split
        bounds[right + 1] = np.inf
    right = 0
    output = np.empty(count, dtype=np.float64)
    for index in range(count):
        while bounds[right + 1] < index:
            right += 1
        site = int(sites[right])
        delta = index - site
        output[index] = delta * delta + values[site]
    return output


def distance_to_sites(sites: np.ndarray) -> np.ndarray:
    """Euclidean pixel distance to the nearest True site."""
    mask = np.asarray(sites, dtype=bool)
    huge = 1.0e12
    working = np.where(mask, 0.0, huge)
    partial = np.empty_like(working)
    for row in range(working.shape[0]):
        partial[row] = _edt_1d(working[row])
    output = np.empty_like(working)
    for col in range(working.shape[1]):
        output[:, col] = _edt_1d(partial[:, col])
    return np.sqrt(np.maximum(output, 0.0))


def _signed_distance_numpy(mask: np.ndarray, spacing_m: float) -> np.ndarray:
    outside = distance_to_sites(mask)
    inside = distance_to_sites(~mask)
    return (outside - inside) * float(spacing_m)


def signed_distance(blocked: np.ndarray, spacing_m: float) -> np.ndarray:
    """Metres. Positive outside blocked cells, negative inside."""
    global _SCIPY_EDT
    mask = np.asarray(blocked, dtype=bool)
    if _SCIPY_EDT is False:
        return _signed_distance_numpy(mask, spacing_m)
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            from scipy.ndimage import distance_transform_edt
        _SCIPY_EDT = True
        spacing = (float(spacing_m), float(spacing_m))
        outside = distance_transform_edt(~mask, sampling=spacing)
        inside = distance_transform_edt(mask, sampling=spacing)
        return outside - inside
    except ImportError:
        _SCIPY_EDT = False
        return _signed_distance_numpy(mask, spacing_m)
