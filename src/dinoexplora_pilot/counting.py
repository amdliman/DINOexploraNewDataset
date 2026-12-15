"""Electron counting of one clean linear frame at an incident dose (the prompt's counting model).

With raw intensity ``I`` and the view's own vacuum probe ``P``: ``s = D / sum(P)``, ``C ~ Poisson(s I)`` and
``I' = C / s``, so ``E[I' | I, D] = I``. Sums, rates and rescaling are float64; the result is finite nonnegative
float32.

.. code-block:: python

    noisy = count_frame(clean, probe_sum=75.175575, dose=9.4868e6, rng=np.random.default_rng(0))
"""

import numpy as np


def dose_quantile(low: float, high: float, quantile: float) -> float:
    """The dose at a quantile of the log-uniform law on [low, high] incident electrons per frame.

    .. code-block:: python

        assert round(dose_quantile(3e6, 3e7, 0.5)) == 9486833
    """
    return float(low * (high / low) ** quantile)


def count_frame(intensity: np.ndarray, probe_sum: float, dose: float, rng: np.random.Generator) -> np.ndarray:
    """One exact Poisson count realization of a clean frame, rescaled to the linear intensity scale.

    Parameters
    ----------
    intensity : np.ndarray
        Clean, finite, nonnegative ``dataMeas[:, :, t]``.
    probe_sum : float
        Sum of the same view's ``dataProbe`` (positive).
    dose : float
        Incident electrons per complete frame (positive).
    rng : np.random.Generator
        Source of the count draw.

    Returns
    -------
    np.ndarray
        ``C / s`` as float32, same shape as ``intensity``.

    Raises
    ------
    ValueError
        If the dose or probe sum is not positive and finite, or the intensity is not finite and nonnegative.

    .. code-block:: python

        noisy = count_frame(clean, probe_sum, 3.78e6, np.random.default_rng([7, 0]))
    """
    if not (np.isfinite(dose) and dose > 0 and np.isfinite(probe_sum) and probe_sum > 0):
        raise ValueError(f"dose {dose!r} and probe sum {probe_sum!r} must be positive and finite")
    rate = np.asarray(intensity, dtype=np.float64)
    if not (np.isfinite(rate).all() and (rate >= 0).all()):
        raise ValueError("intensity must be finite and nonnegative")
    scale = float(dose) / float(probe_sum)
    counts = rng.poisson(scale * rate)
    return (counts / scale).astype(np.float32)
