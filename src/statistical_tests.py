from math import comb, sqrt
from statistics import NormalDist

import numpy as np


def paired_bootstrap(
    values: np.ndarray,
    n_bootstrap: int = 10_000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    if values.ndim != 1:
        raise ValueError("Values must be a one-dimensional array")
    if values.size == 0:
        raise ValueError("Values size must be > 0")
    if not np.isfinite(values).all():
        raise ValueError("Values must be finite")
    if n_bootstrap <= 1:
        raise ValueError("N_BOOTSTRAP must be > 1")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1")

    rng = np.random.default_rng(seed=seed)

    samples = rng.choice(
        values,
        size=(n_bootstrap, len(values)),
        replace=True,
    )

    bootstrap_means = np.mean(samples, axis=1)

    alpha = 1 - confidence_level

    p_lower = alpha / 2 * 100
    p_upper = (1 - alpha / 2) * 100

    ci_lower, ci_upper = np.percentile(bootstrap_means, [p_lower, p_upper])

    return {
        "estimate": float(np.mean(values)),
        "bootstrap_mean": float(np.mean(bootstrap_means)),
        "standard_error": float(np.std(bootstrap_means, ddof=1)),
        "ci_lower": float(ci_lower),
        "ci_upper": float(ci_upper),
    }


def wilson_interval(
    successes: int,
    n: int,
    confidence_level: float = 0.95,
) -> tuple[float, float]:
    if successes < 0:
        raise ValueError("successes must be >= 0")
    if n <= 0:
        raise ValueError("n must be > 0")
    if successes > n:
        raise ValueError("successes must be <= n")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1")

    p = successes / n

    z = NormalDist().inv_cdf((1 + confidence_level) / 2)

    D = 1 + z**2 / n

    C = (p + (z**2) / (2 * n)) / D

    M = z / D * sqrt((p * (1 - p)) / n + (z**2) / (4 * n**2))

    CI_lower = max(0.0, C - M)
    CI_upper = min(1.0, C + M)

    return (CI_lower, CI_upper)


def mcnemar_exact(
    real_to_fake: int,
    fake_to_real: int,
) -> float:
    if real_to_fake < 0 or fake_to_real < 0:
        raise ValueError("real_to_fake and fake_to_real can`t be < 0")
    if real_to_fake == fake_to_real == 0:
        return 1.0
    n = real_to_fake + fake_to_real
    m = min(real_to_fake, fake_to_real)

    res = 0.0

    for k in range(m + 1):
        res += comb(n, k) * (0.5**n)
    return min(1.0, 2 * res)


def holm_correction(p_values: np.ndarray) -> np.ndarray:
    if p_values.ndim != 1:
        raise ValueError("p_values must be a one-dimensional array")

    if p_values.size == 0:
        raise ValueError("p_values must not be empty")

    if not np.isfinite(p_values).all():
        raise ValueError("p_values must be finite")

    if np.any((p_values < 0) | (p_values > 1)):
        raise ValueError("p_values must be between 0 and 1")

    n = len(p_values)

    sorted_indices = np.argsort(p_values)
    sorted_p_values = p_values[sorted_indices]

    multipliers = np.arange(n, 0, -1)

    adjusted = sorted_p_values * multipliers
    adjusted = np.maximum.accumulate(adjusted)
    adjusted = np.clip(adjusted, 0.0, 1.0)

    result = np.empty(n, dtype=np.float64)
    result[sorted_indices] = adjusted

    return result


if __name__ == "__main__":
    print(holm_correction(np.array([0.01, 0.02, 0.03])))
    print(holm_correction(np.array([0.03, 0.01, 0.02])))
    print(holm_correction(np.array([0.20, 0.30, 0.50])))
    print(holm_correction(np.array([0.04])))
