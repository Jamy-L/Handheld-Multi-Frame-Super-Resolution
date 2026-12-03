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
        format_version=4,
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
