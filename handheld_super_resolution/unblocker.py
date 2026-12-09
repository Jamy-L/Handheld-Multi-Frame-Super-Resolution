import cv2
import numpy as np
import slangpy as spy
from scipy.ndimage import convolve1d

from .config import Config
from .debug_writer import DebugWriter
from .utils import DEFAULT_NUMPY_FLOAT_TYPE

TS = 8


def _blur(image: np.ndarray) -> np.ndarray:
    weights = (0.25, 0.5, 0.25)
    return convolve1d(
        convolve1d(image, weights, axis=0, mode="reflect"),
        weights,
        axis=1,
        mode="reflect",
    )


def compute_unblocker_texture(
    ref_raw: np.ndarray,
    config: Config,
    debug_writer: DebugWriter | None = None,
) -> tuple[spy.Texture, spy.Sampler, tuple[float, float], tuple[float, float]]:
    height, width = ref_raw.shape
    tile_size = 2 * TS
    rows, cols = height // tile_size, width // tile_size
    offset_uv = (0.0, 0.0)
    if rows and cols:
        scale_uv = (width / (cols * tile_size), height / (rows * tile_size))
    else:
        scale_uv = (1.0, 1.0)

    if config.unblocker.enabled and rows and cols:
        score = np.ascontiguousarray(
            _compute_scores(ref_raw, config, rows, cols), dtype=DEFAULT_NUMPY_FLOAT_TYPE
        )
    else:
        shape = (rows, cols) if rows and cols else (1, 1)
        score = np.zeros(shape, dtype=DEFAULT_NUMPY_FLOAT_TYPE)

    if debug_writer is not None:
        debug_writer.write_scalar(
            "unblocker", score, config.debug_scales.unblocker, cv2.COLORMAP_MAGMA
        )

    device = spy.current_device()
    sampler = device.create_sampler(
        min_filter=spy.TextureFilteringMode.linear,
        mag_filter=spy.TextureFilteringMode.linear,
        address_u=spy.TextureAddressingMode.clamp_to_edge,
        address_v=spy.TextureAddressingMode.clamp_to_edge,
    )
    texture = device.create_texture(
        type=spy.TextureType.texture_2d,
        width=score.shape[1],
        height=score.shape[0],
        format=spy.Format.r32_float,
        mip_count=1,
        usage=spy.TextureUsage.shader_resource,
        data=score,
        sampler=sampler,
        label="unblocker",
    )
    return texture, sampler, offset_uv, scale_uv


def _compute_scores(
    ref_raw: np.ndarray,
    config: Config,
    rows: int,
    cols: int,
) -> np.ndarray:
    ref_raw = ref_raw[: 2 * rows * TS, : 2 * cols * TS]
    green1 = ref_raw[::2, 1::2]
    green2 = ref_raw[1::2, ::2]
    tile_shape = (rows, TS, cols, TS)

    coarse_tiles = _blur((green1 + green2) * 0.5).reshape(tile_shape)
    coarse_variance = coarse_tiles.var(axis=(1, 3), dtype=np.float64)

    fine_tiles = np.stack((green1, green2)).reshape((2, *tile_shape))
    fine_variance = fine_tiles.var(axis=(0, 2, 4), dtype=np.float64)
    alpha = config.noise_model.alpha
    beta = config.noise_model.beta
    if alpha is not None and beta is not None:
        green_alpha = (alpha[1] + alpha[3]) * 0.5
        green_beta = (beta[1] + beta[3]) * 0.5
        signal = fine_tiles.mean(axis=(0, 2, 4), dtype=np.float64).clip(min=0)
        fine_variance -= 4.0 * (green_beta + signal * green_alpha)

    unblocker = config.unblocker
    textured = coarse_variance > 0
    score = np.zeros_like(fine_variance)
    ratio = np.sqrt(fine_variance[textured].clip(min=0) / coarse_variance[textured])
    score[textured] = unblocker.fallback_value * (ratio / unblocker.s - unblocker.t)
    score[~textured & (fine_variance > 0)] = unblocker.fallback_value
    return _blur(score.clip(0, 1))
