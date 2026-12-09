"""Build the packed noise texture and its endpoint-to-texel mapping."""

from pathlib import Path

import numpy as np
import slangpy as spy

from .monte_carlo import generate_noise_lut, save_diagnostic_plot

RGB_NOISE_LUT_ROW = 2


def create_zero_noise_lut(device):
    return _upload_noise_lut(device, np.zeros((3, 10, 4), dtype=np.float32))


def create_noise_lut(
    device,
    alpha,
    beta,
    *,
    points,
    samples_per_point,
    seed,
    diagnostic_path: Path | None = None,
):
    limit = device.info.limits.max_texture_dimension_2d
    if points > limit:
        raise ValueError(
            f"noise LUT has {points} points; device 2D texture limit is {limit}"
        )
    grid, rgb_mse = generate_noise_lut(
        alpha, beta, points=points, samples_per_point=samples_per_point, seed=seed
    )
    if not np.isfinite(rgb_mse).all():
        raise ValueError("noise LUT statistics must be finite")
    if diagnostic_path is not None:
        save_diagnostic_plot(diagnostic_path, grid, rgb_mse)
    # The shaders sample RGB MSE from row 2.
    data = np.pad(rgb_mse, ((RGB_NOISE_LUT_ROW, 0), (0, 0), (0, 0)))
    return _upload_noise_lut(device, data)


def _upload_noise_lut(device, data):
    points = data.shape[1]
    texture = device.create_texture(
        width=points,
        height=data.shape[0],
        mip_count=1,
        format=spy.Format.rgba32_float,
        usage=spy.TextureUsage.shader_resource,
        data=np.ascontiguousarray(data),
        sampler=device.create_sampler(
            min_filter=spy.TextureFilteringMode.linear,
            mag_filter=spy.TextureFilteringMode.linear,
            address_u=spy.TextureAddressingMode.clamp_to_edge,
            address_v=spy.TextureAddressingMode.clamp_to_edge,
        ),
        label="noise_estimates",
    )
    # Flow convention: uv = ((signal, row) - offset) * scale.
    # Map integer rows to texel centers.
    offset = (-0.5 / (points - 1), -0.5)
    scale = ((points - 1) / points, 1 / data.shape[0])
    return texture, offset, scale
