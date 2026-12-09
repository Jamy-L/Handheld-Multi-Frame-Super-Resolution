"""Monte Carlo estimation of noise after the square-root RAW transform."""

import numpy as np

from .noise_profile import expand_noise_profile_to_rgbg

DEFAULT_POINTS = 10
DEFAULT_SAMPLES_PER_POINT = 4096
DEFAULT_SEED = 0


def generate_noise_lut(
    alpha,
    beta,
    *,
    points=DEFAULT_POINTS,
    samples_per_point=DEFAULT_SAMPLES_PER_POINT,
    seed=DEFAULT_SEED,
):
    """Return the square-root signal grid and a float32 RGB MSE texture."""
    if points < 2 or samples_per_point < 1 or seed < 0:
        raise ValueError("require points >= 2, samples per point >= 1 and seed >= 0")
    alpha, beta = np.asarray(expand_noise_profile_to_rgbg(alpha, beta))
    if not all(np.isfinite(v).all() and (v >= 0).all() for v in (alpha, beta)):
        raise ValueError("noise coefficients must be finite and nonnegative")
    grid = np.linspace(0.0, 1.0, points)
    texture = np.zeros((1, points, 4), dtype=np.float32)
    # Every column uses the same Gaussian sequence.
    rng = np.random.Generator(np.random.MT19937(seed))
    draws = rng.standard_normal((samples_per_point, 4))
    for i, u in enumerate(grid):
        mean = u * u
        sigma = np.sqrt(beta + alpha * mean)
        raw = mean + draws * sigma
        errors = np.sqrt(np.maximum(raw, 0)) - u
        mse_r, mse_g1, mse_b, mse_g2 = np.mean(errors**2, axis=0)
        texture[0, i, :3] = mse_r, 0.25 * (mse_g1 + mse_g2), mse_b
    return grid, texture


def save_diagnostic_plot(path, grid, texture):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(8, 4), layout="constrained")
    axis = figure.subplots()
    for channel, (label, color) in enumerate(
        (("R MSE", "r"), ("Averaged green MSE", "g"), ("B MSE", "b"))
    ):
        axis.plot(grid**2, texture[0, :, channel], ".-", color=color, label=label)
    if np.any(texture > 0):
        axis.set_yscale("log")
    axis.grid(True, which="major", alpha=0.4)
    axis.grid(True, which="minor", alpha=0.15)
    axis.set_xlabel("Linear RAW brightness (u²)")
    axis.legend()
    figure.savefig(path.with_suffix(".diagnostics.png"))
