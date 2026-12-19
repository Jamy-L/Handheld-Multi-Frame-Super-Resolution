"""
Created on Tue Mar 21 16:44:36 2023

@author: jamyl
"""

import glob
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import exifread
import numpy as np
import rawpy
import tifffile

from . import raw2rgb
from .noise_profile import (
    noise_profile_from_tags,
)
from .utils import DEFAULT_NUMPY_FLOAT_TYPE
from .utils_image import cfa_to_rggb

# See "PhotometricInterpretation in" https://exiftool.org/TagNames/EXIF.html
PHOTO_INTER = {
    0: "WhiteIsZero",
    1: "BlackIsZero",
    2: "RGB",
    3: "RGB Palette",
    4: "Transparency Mask",
    5: "CMYK",
    6: "YCbCr",
    8: "CIELab",
    9: "ICCLab",
    10: "ITULab",
    32803: "Color Filter Array",
    32844: "Pixar LogL",
    32845: "Pixar LogLuv",
    32892: "Sequential Color Filter",
    34892: "Linear Raw",
    51177: "Depth Map",
    52527: "Semantic Mask",
}

# Supported Photometric Interpretations
SUPPORTED = [1, 32803]


@dataclass
class DNGStack:
    """Images, metadata, calibration values, and paths for a DNG burst."""

    burst_path: Path
    raw_paths: tuple[Path, ...]
    reference_index: int
    ref_raw: np.ndarray
    raw_comp: np.ndarray
    iso: int
    tags: dict[str, Any]
    cfa: np.ndarray
    xyz2cam: np.ndarray
    camera_to_srgb: np.ndarray
    white_balance: np.ndarray
    white_level: int
    black_levels: np.ndarray
    alpha: tuple[float, float, float, float] | None
    beta: tuple[float, float, float, float] | None
    photometric_interpretation: int | None = None

    @property
    def reference_path(self) -> Path:
        """Path of the frame used as the reference image."""
        return self.raw_paths[self.reference_index]

    @property
    def comparison_paths(self) -> tuple[Path, ...]:
        """Paths of all non-reference frames, in stack order."""
        return (
            self.raw_paths[: self.reference_index]
            + self.raw_paths[self.reference_index + 1 :]
        )

    def get_raw_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        # Array RGGB by design
        # wb is given as r g1 b g2
        ref = self.ref_raw.astype(DEFAULT_NUMPY_FLOAT_TYPE)
        ref[::2, ::2] = (ref[::2, ::2] - self.black_levels[0]) / (
            self.white_level - self.black_levels[0]
        )
        ref[::2, 1::2] = (ref[::2, 1::2] - self.black_levels[1]) / (
            self.white_level - self.black_levels[1]
        )
        ref[1::2, ::2] = (ref[1::2, ::2] - self.black_levels[3]) / (
            self.white_level - self.black_levels[3]
        )
        ref[1::2, 1::2] = (ref[1::2, 1::2] - self.black_levels[2]) / (
            self.white_level - self.black_levels[2]
        )

        comp = self.raw_comp.astype(DEFAULT_NUMPY_FLOAT_TYPE)
        comp[:, ::2, ::2] = (comp[:, ::2, ::2] - self.black_levels[0]) / (
            self.white_level - self.black_levels[0]
        )
        comp[:, ::2, 1::2] = (comp[:, ::2, 1::2] - self.black_levels[1]) / (
            self.white_level - self.black_levels[1]
        )
        comp[:, 1::2, ::2] = (comp[:, 1::2, ::2] - self.black_levels[3]) / (
            self.white_level - self.black_levels[3]
        )
        comp[:, 1::2, 1::2] = (comp[:, 1::2, 1::2] - self.black_levels[2]) / (
            self.white_level - self.black_levels[2]
        )
        return ref, comp


def _read_white_balance(raw: rawpy.RawPy) -> np.ndarray:
    white_balance = np.array(raw.camera_whitebalance)
    assert len(white_balance) == 4, f"Unexpected camera_whitebalance: {white_balance!r}"
    if white_balance[-1] == 0:
        warnings.warn(
            f"Camera white balance ends with 0: {white_balance!r}. Using the second green channel's value instead."
        )
        white_balance[-1] = white_balance[1]
    return white_balance


def load_dng_burst(burst_path: str | Path) -> DNGStack:
    """
    Loads a dng burst into numpy arrays, and their exif tags.

    Parameters
    ----------
    burst_path : Path or str
        Path of the folder containing the .dngs

    Returns
    -------
    DNGStack
        Loaded frames, metadata, calibration values, and source paths.

    """
    ref_id = 0
    raw_comp = []

    burst_path = Path(burst_path)

    #### Read dng as numpy arrays
    raw_path_list = sorted(glob.glob(os.path.join(burst_path.as_posix(), "*.dng")))
    assert len(raw_path_list) != 0, (
        "At least one raw .dng file must be present in the burst folder."
    )

    for index, raw_path in enumerate(raw_path_list):
        with rawpy.imread(raw_path) as rawObject:
            if index != ref_id:
                raw_comp.append(
                    rawObject.raw_image.copy()
                )  # copy otherwise image data is lost when the rawpy object is closed
    raw_comp = np.array(raw_comp)

    raw = rawpy.imread(raw_path_list[ref_id])
    ref_raw = raw.raw_image.copy()

    #### Reading tags of the reference image
    xyz2cam = raw2rgb.get_xyz2cam_from_exif(raw_path_list[ref_id])
    camera_to_srgb = raw2rgb.get_camera_to_srgb_matrix(raw, xyz2cam)

    # reading exifs for white level, black level and CFA
    with open(raw_path_list[ref_id], "rb") as raw_file:
        tags = exifread.process_file(raw_file)

    photometric_interpretation = tags.get("Image PhotometricInterpretation", None)
    if photometric_interpretation:
        photometric_interpretation = photometric_interpretation.values[0]
        if photometric_interpretation not in SUPPORTED:
            warnings.warn(
                "The input images have a photometric interpretation "
                f'of type "{PHOTO_INTER[photometric_interpretation]}", but only {[PHOTO_INTER[i] for i in SUPPORTED]!s} are supprted.'
            )

    else:
        warnings.warn(
            "PhotometricInterpretation could not be found in image tags. "
            f"Please ensure that it is one of {[PHOTO_INTER[i] for i in SUPPORTED]!s}"
        )

    white_level = int(raw.white_level)  # there is only one white level
    # exifread method is inconsistent because camera manufacters can put
    # this under many different tags.

    if (
        raw.color_desc != b"RGBG"
    ):  # This has nothing to do with the CFA, just the order of the color wb channels
        raise NotImplementedError(f"Unexpected color_desc: {raw.color_desc!r}")
    black_levels = np.asarray(raw.black_level_per_channel)  # R, G1, B, G2
    white_balance = _read_white_balance(raw)

    assert raw.raw_pattern is not None, "Could not read CFA"
    CFA = raw.raw_pattern.copy()  # copying to ensure contiguity of the array
    CFA[CFA == 3] = (
        1  # Rawpy gives channel 3 to the second green channel. Setting both greens to 1
    )
    raw.close()

    if "EXIF ISOSpeedRatings" in tags:
        iso = int(str(tags["EXIF ISOSpeedRatings"]))
    elif "Image ISOSpeedRatings" in tags:
        iso = int(str(tags["Image ISOSpeedRatings"]))
    else:
        raise AttributeError(
            "ISO value could not be found in both EXIF and Image type."
        )

    # Clipping ISO to 100 from below
    iso = max(100, iso)
    iso = min(3200, iso)

    if "Image Tag 0xC761" in tags:
        alpha, beta = noise_profile_from_tags(tags)
    else:
        warnings.warn(
            "DNG does not contain a NoiseProfile (0xC761) tag; "
            "pass --noise-model.alpha and --noise-model.beta."
        )
        alpha = beta = None

    assert (type_ := type(ref_raw[0, 0])) == (y := type(raw_comp[0, 0, 0])), (
        f"Reference and comp images should have the same data type, got {type_} and {y}."
    )
    assert np.issubdtype(type_, np.integer), (
        f"Input DNG images are not in integer format: is the input valid RAW data? Got {type_}."
    )

    # Flip to rggb
    ref_raw = cfa_to_rggb(ref_raw, CFA)
    raw_comp = cfa_to_rggb(raw_comp, CFA)

    return DNGStack(
        burst_path=burst_path,
        raw_paths=tuple(Path(raw_path) for raw_path in raw_path_list),
        reference_index=ref_id,
        ref_raw=ref_raw,
        raw_comp=raw_comp,
        iso=iso,
        tags=tags,
        cfa=CFA,
        xyz2cam=xyz2cam,
        camera_to_srgb=camera_to_srgb,
        white_balance=white_balance,
        white_level=white_level,
        black_levels=black_levels,
        alpha=alpha,
        beta=beta,
        photometric_interpretation=photometric_interpretation,
    )


def save_as_dng(
    np_img: np.ndarray, ref_dng_path: str | Path, outpath: str | Path
) -> None:
    """Write white-balanced merge output as a 16-bit LinearRaw DNG."""
    if np_img.ndim != 3 or np_img.shape[-1] != 3:
        raise ValueError(f"Expected HxWx3 camera RGB, got {np_img.shape}")

    with rawpy.imread(str(ref_dng_path)) as raw:
        red, green1, blue, green2 = _read_white_balance(raw)
    gains = np.array(
        [red, (green1 + green2) * 0.5, blue], dtype=DEFAULT_NUMPY_FLOAT_TYPE
    )
    if not np.all(np.isfinite(gains) & (gains > 0)):
        raise ValueError(f"Invalid reference white balance gains: {gains}")

    linear = np_img / gains
    np.clip(linear, 0, 1, out=linear)
    np.nan_to_num(linear, copy=False)
    white_level = np.iinfo(np.uint16).max
    linear *= white_level
    pixels = np.rint(linear, out=linear).astype(np.uint16)

    camera_tags = (
        "Make",
        "Model",
        "Orientation",
        "UniqueCameraModel",
        "ColorMatrix1",
        "ColorMatrix2",
        "CameraCalibration1",
        "CameraCalibration2",
        "AnalogBalance",
        "AsShotNeutral",
        "AsShotWhiteXY",
        "BaselineExposure",
        "CalibrationIlluminant1",
        "CalibrationIlluminant2",
        "ForwardMatrix1",
        "ForwardMatrix2",
        "CameraCalibrationSignature",
        "ProfileCalibrationSignature",
    )
    with tifffile.TiffFile(ref_dng_path) as reference:
        tags = reference.pages[0].tags
        extratags = [
            (tag.code, tag.dtype, tag.count, tag.value, False)
            for name in camera_tags
            if (tag := tags.get(name)) is not None
        ]
        if "Orientation" not in tags:
            extratags.append((274, "H", 1, 1, False))

    extratags.extend(
        [
            (50706, "B", 4, (1, 4, 0, 0), False),
            (50707, "B", 4, (1, 1, 0, 0), False),
            (50713, "H", 2, (1, 1), False),
            (50714, "I", 3, (0, 0, 0), False),
            (50717, "I", 3, (white_level,) * 3, False),
        ]
    )
    output = Path(outpath).with_suffix(".dng")
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / output.name
        tifffile.imwrite(
            staged,
            pixels,
            bigtiff=False,
            photometric=tifffile.PHOTOMETRIC.LINEAR_RAW,
            planarconfig="contig",
            extrasamples=False,
            subfiletype=0,
            metadata=None,
            extratags=extratags,
        )
        staged.replace(output)
