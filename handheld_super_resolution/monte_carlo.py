import argparse
from pathlib import Path

import numpy as np

from .noise_profile import expand_noise_profile_to_rgbg, read_dng_noise_profile


def generate_noise_lut(alpha, beta, *, points=10, samples_per_point=4096, seed=0):
    if points < 2 or samples_per_point < 1 or seed < 0:
        raise ValueError("require points >= 2, samples per point >= 1 and seed >= 0")
    alpha, beta = np.asarray(expand_noise_profile_to_rgbg(alpha, beta))
    if not all(np.isfinite(v).all() and (v >= 0).all() for v in (alpha, beta)):
        raise ValueError("noise coefficients must be finite and nonnegative")
    grid = np.linspace(0.0, 1.0, points)
    texture = np.zeros((3, points, 4), dtype=np.float32)
    weights = np.array([1, 2, 1, 2, 4, 2, 1, 2, 1]) / 16
    # Every column uses the same Gaussian sequence.
    rng = np.random.Generator(np.random.MT19937(seed))
    # Sample 9 quads, each has 4 noise realisiations
    draws = rng.standard_normal((samples_per_point, 9, 4))
    draws_bis = rng.standard_normal(draws.shape)
    for i, u in enumerate(grid):
        mean = u * u
        sigma = np.sqrt(beta + alpha * mean)
        raw = mean + draws * sigma
        raw_bis = mean + draws_bis * sigma
        # Apply the 0 clip + sqrt for both draws
        r, g1, b, g2 = np.moveaxis(np.sqrt(np.maximum(raw, 0)), -1, 0)
        r_bis, g1_bis, b_bis, g2_bis = np.moveaxis(
            np.sqrt(np.maximum(raw_bis, 0)), -1, 0
        )
        # Luma computation
        y = (r + g1 + g2 + b) / 4
        y_bis = (r_bis + g1_bis + g2_bis + b_bis) / 4
        # Error estimated noisy luma (3x3 filtered) and real luma
        y_error = np.mean((y @ weights - u) ** 2)
        # Error same for c1, c2 (gt is 0)
        c1 = ((-r + g1 + g2 - b) / 4) @ weights
        c2 = (r / 2 - b / 4) @ weights
        texture[0, i] = (
            y_error,
            np.mean(c1**2),
            np.mean(c2**2),
            np.sqrt(y_error + y.var(axis=1).mean()),
        )
        texture[1, i, 0] = np.sqrt(np.mean(((g1 - g2) ** 2) @ weights))
        texture[1, i, 1] = np.mean((y - y_bis) ** 2)
        # Use the center quad of each trial for the single-quad RGB errors.
        mse_r, mse_g1, mse_b, mse_g2 = (
            np.mean((channel[:, 4] - u) ** 2) for channel in (r, g1, b, g2)
        )
        texture[2, i, :3] = mse_r, 0.25 * (mse_g1 + mse_g2), mse_b
    return grid, texture


def save_diagnostic_plot(path, grid, texture):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(8, 10), layout="constrained")
    for row, (axis, labels) in enumerate(
        zip(
            figure.subplots(3),
            (
                (
                    "Y MSE",
                    "C1 MSE",
                    "C2 MSE",
                    "noise floor",
                ),
                ("RMS(G1 − G2)", "Mean squared difference between Y draws"),
                ("R MSE", "0.5x(G1+G2)  MSE", "B MSE"),
            ),
        )
    ):
        for channel, label in enumerate(labels):
            color = ("r", "g", "b")[channel] if row == 2 else None
            axis.plot(grid**2, texture[row, :, channel], ".-", color=color, label=label)
        axis.set_yscale("log")
        axis.grid(True, which="major", alpha=0.4)
        axis.grid(True, which="minor", alpha=0.15)
        axis.set_xlabel("Linear RAW brightness (u²)")
        axis.legend()
    figure.savefig(path.with_suffix(".diagnostics.png"))


def _parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--dng", type=Path, help="DNG whose NoiseProfile supplies alpha/beta"
    )
    source.add_argument(
        "--alpha", nargs="+", type=float, help="1, 3, or 4 alpha values"
    )
    parser.add_argument(
        "--beta",
        nargs="+",
        type=float,
        help="1, 3, or 4 beta values; required with --alpha",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--points", type=int, default=10)
    parser.add_argument("--samples-per-point", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = _parse_args(argv)
    if args.dng is not None:
        if args.beta is not None:
            raise SystemExit("--beta may only be used together with --alpha")
        alpha, beta = read_dng_noise_profile(args.dng)
        source_dng = str(args.dng)
    else:
        if args.beta is None:
            raise SystemExit("--beta is required when --alpha is used")
        alpha, beta = expand_noise_profile_to_rgbg(args.alpha, args.beta)
        source_dng = ""

    if args.output.exists() and not args.overwrite:
        raise SystemExit(
            f"output already exists: {args.output}; pass --overwrite to replace it"
        )
    if args.output.suffix.lower() != ".npz":
        raise SystemExit("--output must end in .npz")

    print(f"alpha RGBG (R, G1, B, G2): {alpha}")
    print(f"beta  RGBG (R, G1, B, G2): {beta}")
    grid, texture = generate_noise_lut(
        alpha,
        beta,
        points=args.points,
        samples_per_point=args.samples_per_point,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        format_version=3,
        texture=texture,
        brightness=grid,
        alpha=alpha,
        beta=beta,
        samples_per_point=args.samples_per_point,
        seed=args.seed,
        source_dng=source_dng,
    )
    save_diagnostic_plot(args.output, grid, texture)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
