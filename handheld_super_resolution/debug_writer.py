"""Stream pipeline diagnostics to disk without retaining full frame stacks."""

import re
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from .config import DebugScales
from .utils_image import apply_orientation, rggb_to_cfa

RGBColor = tuple[int, int, int]

NAN_COLOR: RGBColor = (255, 0, 255)
POS_INF_COLOR: RGBColor = (255, 0, 0)
NEG_INF_COLOR: RGBColor = (0, 0, 255)


class DebugWriter:
    """Render and save numbered debug images, one frame at a time."""

    _CATEGORY_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")

    def __init__(
        self,
        root: str | Path = "debug",
        *,
        cfa: NDArray | None = None,
        orientation: int = 1,
        scales: DebugScales | None = None,
    ) -> None:
        self.scales = scales or DebugScales()
        if not np.isfinite(self.scales.flow_max_radius) or self.scales.flow_max_radius <= 0:
            raise ValueError("flow_max_radius must be finite and positive")
        self.root = Path(root)
        self.cfa = cfa
        self.orientation = orientation
        self.run_dir = self._create_run_directory()
        self.frame_id = -1

    def next_frame(self) -> int:
        """Advance the shared frame ID used by every debug category."""
        self.frame_id += 1
        return self.frame_id

    def write_rgb(self, category: str, frame: NDArray) -> Path:
        """Save a one- or three-channel image whose finite range is [0, 1]."""
        frame = np.asarray(frame)
        if frame.ndim == 2:
            frame = frame[..., None]
        if frame.ndim != 3 or frame.shape[-1] not in (1, 3):
            raise ValueError(
                "RGB debug frames must have shape (height, width), "
                "(height, width, 1), or (height, width, 3)"
            )

        nan_mask, pos_inf_mask, neg_inf_mask = self._invalid_masks(frame)
        rgb = self._to_uint8(frame, lower=0, upper=1)
        if rgb.shape[-1] == 1:
            rgb = np.repeat(rgb, 3, axis=-1)
        self._paint_invalid(rgb, nan_mask, pos_inf_mask, neg_inf_mask)
        return self._write(category, rgb)

    def write_scalar(
        self,
        category: str,
        values: NDArray,
        value_range: tuple[float, float] | None = (0, 1),
        colormap: int = cv2.COLORMAP_VIRIDIS,
    ) -> Path:
        """Render a scalar field with a colormap and save it as RGB."""
        values = np.asarray(values)
        if values.ndim != 2:
            raise ValueError("Scalar debug frames must have shape (height, width)")
        if value_range is None:
            value_range = self._finite_range(values)

        nan_mask, pos_inf_mask, neg_inf_mask = self._invalid_masks(values)
        grayscale = self._to_uint8(values, *value_range)
        bgr = cv2.applyColorMap(grayscale, colormap)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self._paint_invalid(rgb, nan_mask, pos_inf_mask, neg_inf_mask)
        return self._write(category, rgb, legend=(value_range, colormap))

    def write_local_stats(self, guide: NDArray, *, reference: bool = False) -> None:
        prefix = "ref_" if reference else ""
        # The shader stores (Y, Cg, Co, std) and sums the two green samples.
        y, cg, co = guide[..., 0], guide[..., 1], guide[..., 2]
        frame = np.stack((y - cg + co, y + cg, y - cg - co), axis=-1)
        self.write_rgb(f"{prefix}rgb_guides", frame)
        std = guide[..., 3]
        self.write_scalar(f"{prefix}guide_std", std, value_range=self.scales.guide_std)

    def write_scalar_channels(
        self,
        category: str,
        values: NDArray,
        channel_names: tuple[str, ...],
        value_range: tuple[float, float] | None = None,
        colormap: int = cv2.COLORMAP_VIRIDIS,
    ) -> tuple[Path, ...]:
        """Save each channel separately using one shared color scale."""
        values = np.asarray(values)
        if values.ndim != 3:
            raise ValueError(
                "Channel debug data must have shape (height, width, channels)"
            )
        if values.shape[-1] != len(channel_names):
            raise ValueError("A name must be provided for every debug channel")

        if value_range is None:
            value_range = self._finite_range(values)

        return tuple(
            self.write_scalar(
                f"{category}_{channel_name}",
                values[..., channel_id],
                value_range,
                colormap,
            )
            for channel_id, channel_name in enumerate(channel_names)
        )

    def write_grayscale_pyramid(
        self,
        category: str,
        levels: Iterable[NDArray],
    ) -> tuple[Path, ...]:
        """Save fine-to-coarse grayscale pyramid levels in separate categories."""
        return tuple(
            self.write_rgb(f"{category}_level_{level_id}", level)
            for level_id, level in enumerate(levels)
        )

    def write_precision_matrix(
        self, category: str, packed: NDArray
    ) -> tuple[Path, Path]:
        """Visualize the largest precision eigenvalue and its unoriented axis."""
        components = packed[..., :3]
        invalid = self._invalid_masks(components)
        xx, yy, xy = np.moveaxis(
            np.nan_to_num(components.astype(np.float64), nan=0, posinf=0, neginf=0),
            -1,
            0,
        )
        # Analytic eigendecomposition of the symmetric 2x2 precision matrix.
        gap = np.hypot(xx - yy, 2 * xy)
        largest = (xx + yy + gap) / 2
        for mask, marker in zip(invalid, (np.nan, np.inf, -np.inf)):
            largest[mask] = marker
        bounds = self.scales.precision_eigenvalue
        strength_path = self.write_scalar(f"{category}_eigenvalue", largest, bounds)

        # Twice the principal-axis angle maps the half-turn onto the full hue wheel.
        hue = np.mod(np.arctan2(2 * xy, xx - yy), 2 * np.pi)
        hsv = np.empty((*largest.shape, 3), dtype=np.uint8)
        hsv[..., 0] = np.floor(hue * (180 / (2 * np.pi))) % 180
        hsv[..., 1] = np.where(gap > 0, 255, 0)
        hsv[..., 2] = self._to_uint8(largest, *bounds)
        rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        self._paint_invalid(rgb, *invalid)
        return strength_path, self._write(f"{category}_direction", rgb)

    def write_flow(self, category: str, flow: NDArray) -> Path:
        """Render a ``(dx, dy)`` flow field with the conventional HSV map.

        Direction is encoded as hue and magnitude relative to flow_max_radius as
        brightness. Zero motion is black.
        """
        flow = np.asarray(flow)
        if flow.ndim != 3 or flow.shape[-1] != 2:
            raise ValueError("Optical flow must have shape (height, width, 2)")

        nan_mask, pos_inf_mask, neg_inf_mask = self._invalid_masks(flow)
        finite_flow = np.nan_to_num(flow, nan=0, posinf=0, neginf=0)
        dx = finite_flow[..., 0].astype(np.float32, copy=False)
        dy = finite_flow[..., 1].astype(np.float32, copy=False)
        magnitude, angle = cv2.cartToPolar(dx, dy, angleInDegrees=True)

        hsv = np.zeros((*flow.shape[:2], 3), dtype=np.uint8)
        hsv[..., 0] = np.floor(np.mod(angle, 360) / 2).astype(np.uint8)
        hsv[..., 1] = 255
        hsv[..., 2] = self._to_uint8(magnitude, 0, self.scales.flow_max_radius)

        rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        self._paint_invalid(rgb, nan_mask, pos_inf_mask, neg_inf_mask)
        return self._write(category, rgb)

    @staticmethod
    def _invalid_masks(values: NDArray) -> tuple[NDArray, NDArray, NDArray]:
        nan_mask = np.isnan(values)
        pos_inf_mask = np.isposinf(values)
        neg_inf_mask = np.isneginf(values)
        if values.ndim == 3:
            nan_mask = nan_mask.any(axis=-1)
            pos_inf_mask = pos_inf_mask.any(axis=-1)
            neg_inf_mask = neg_inf_mask.any(axis=-1)

        # Give NaN precedence, followed by positive and then negative infinity.
        pos_inf_mask &= ~nan_mask
        neg_inf_mask &= ~nan_mask & ~pos_inf_mask
        return nan_mask, pos_inf_mask, neg_inf_mask

    @staticmethod
    def _to_uint8(values: NDArray, lower: float, upper: float) -> NDArray:
        if not np.isfinite(lower) or not np.isfinite(upper) or upper <= lower:
            raise ValueError(
                "The debug value range must contain two finite increasing values"
            )
        values = np.nan_to_num(values, nan=lower, posinf=upper, neginf=lower)
        normalized = np.clip((values - lower) / (upper - lower), 0, 1)
        return np.round(normalized * 255).astype(np.uint8)

    @staticmethod
    def _finite_range(values: NDArray) -> tuple[float, float]:
        finite_values = values[np.isfinite(values)]
        if finite_values.size == 0:
            return 0, 1

        lower = float(np.min(finite_values))
        upper = float(np.max(finite_values))
        if lower == upper:
            if lower > 0:
                return 0, upper
            if upper < 0:
                return lower, 0
            return 0, 1
        return lower, upper

    @staticmethod
    def _paint_invalid(
        rgb: NDArray,
        nan_mask: NDArray,
        pos_inf_mask: NDArray,
        neg_inf_mask: NDArray,
    ) -> None:
        rgb[nan_mask] = NAN_COLOR
        rgb[pos_inf_mask] = POS_INF_COLOR
        rgb[neg_inf_mask] = NEG_INF_COLOR

    def _write(
        self, category: str, rgb: NDArray,
        legend: tuple[tuple[float, float], int] | None = None,
    ) -> Path:
        path = self._frame_path(category)
        if self.cfa is not None:
            rgb = np.moveaxis(rggb_to_cfa(np.moveaxis(rgb, -1, 0), self.cfa), 0, -1)
        rgb = apply_orientation(rgb, self.orientation)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if legend is not None:
            bgr = self._append_colorbar(bgr, *legend)
        if not cv2.imwrite(str(path), bgr):
            raise OSError(f"Could not write debug frame to {path}")
        return path

    @staticmethod
    def _append_colorbar(bgr: NDArray, bounds: tuple[float, float], colormap: int) -> NDArray:
        height, width = bgr.shape[:2]
        canvas_height = max(height, 72)
        top, bottom = 10, canvas_height - 11
        ramp = np.linspace(255, 0, bottom - top + 1).round().astype(np.uint8)
        bar = cv2.applyColorMap(ramp[:, None], colormap)
        lower, upper = bounds
        labels = [
            (top, upper), ((top + bottom) // 2, (upper + lower) / 2), (bottom, lower)
        ]
        font = cv2.FONT_HERSHEY_SIMPLEX
        ticks = [(y, f"{value:.4g}") for y, value in labels]
        label_width = max(cv2.getTextSize(label, font, 0.45, 1)[0][0] for _, label in ticks)
        canvas = np.zeros((canvas_height, width + 32 + label_width, 3), dtype=np.uint8)
        canvas[:height, :width] = bgr
        canvas[top:bottom + 1, width + 6:width + 20] = bar
        for y, label in ticks:
            cv2.putText(canvas, label, (width + 25, y + 4), font, 0.45,
                        (255, 255, 255), 1, cv2.LINE_AA)
        return canvas

    def _frame_path(self, category: str) -> Path:
        if self.frame_id < 0:
            raise RuntimeError("Call next_frame() before writing debug output")
        if not self._CATEGORY_PATTERN.fullmatch(category):
            raise ValueError(f"Invalid debug category: {category!r}")

        directory = self.run_dir / category
        directory.mkdir(parents=True, exist_ok=True)
        return directory / f"frame_{self.frame_id:04d}.png"

    def _create_run_directory(self) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().astimezone().strftime("%Y-%m-%d_%H-%M-%S_%f")
        run_dir = self.root / timestamp

        collision_id = 0
        while True:
            try:
                run_dir.mkdir()
                return run_dir
            except FileExistsError:
                collision_id += 1
                run_dir = self.root / f"{timestamp}_{collision_id:02d}"
