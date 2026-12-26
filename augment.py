"""Light augmentation and controlled occlusion for preprocessed fundus images."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

__all__ = [
    "AUGMENTATION_PLAN",
    "AUGMENTATION_PLAN_BY_NAME",
    "AugmentationSpec",
    "DEFAULT_PROTECTION_CONFIG",
    "OCCLUSION_LEVEL_RANGES",
    "OcclusionPlacementError",
    "ProtectionConfig",
    "ProtectionResult",
    "apply_augmentation",
    "apply_occlusion",
    "build_affine_matrix",
    "make_protected_mask",
    "warp_binary_mask",
]


@dataclass(frozen=True, slots=True)
class AugmentationSpec:
    """One deterministic geometric + photometric augmentation.

    Geometry is applied first as one affine matrix (rotation about the image
    centre, then scale, then translation). Photometric scaling uses 127.5 as
    the mid-grey pivot and a final Gaussian blur is applied last. All
    transformations operate on the 768x768 preprocessed arrays.
    """

    name: str = "identity"
    rotation_deg: float = 0.0
    scale: float = 1.0
    translate_x_px: float = 0.0
    translate_y_px: float = 0.0
    brightness_delta: float = 0.0
    contrast_factor: float = 1.0
    blur_sigma: float = 0.0


# Single-axis validation points plus two mild combined specs.  Translations
# are 15 / 768 = 1.95% of the working image width.  Every planned value is
# deliberately non-trivial so the plan is not a set of no-ops for 768 images.
AUGMENTATION_PLAN: tuple[AugmentationSpec, ...] = (
    AugmentationSpec("rotation_minus_4", rotation_deg=-4.0),
    AugmentationSpec("rotation_plus_4", rotation_deg=4.0),
    AugmentationSpec("scale_096", scale=0.96),
    AugmentationSpec("scale_104", scale=1.04),
    AugmentationSpec("translate_x_minus_15", translate_x_px=-15.0),
    AugmentationSpec("translate_x_plus_15", translate_x_px=15.0),
    AugmentationSpec("translate_y_minus_15", translate_y_px=-15.0),
    AugmentationSpec("translate_y_plus_15", translate_y_px=15.0),
    AugmentationSpec("brightness_minus_12", brightness_delta=-12.0),
    AugmentationSpec("brightness_plus_12", brightness_delta=12.0),
    AugmentationSpec("contrast_095", contrast_factor=0.95),
    AugmentationSpec("contrast_105", contrast_factor=1.05),
    AugmentationSpec("blur_08", blur_sigma=0.8),
    AugmentationSpec("blur_10", blur_sigma=1.0),
    AugmentationSpec(
        "mild_combined_a",
        rotation_deg=-2.5,
        scale=0.98,
        translate_x_px=12.0,
        translate_y_px=-8.0,
        brightness_delta=6.0,
        contrast_factor=0.97,
        blur_sigma=0.8,
    ),
    AugmentationSpec(
        "mild_combined_b",
        rotation_deg=2.5,
        scale=1.02,
        translate_x_px=-12.0,
        translate_y_px=8.0,
        brightness_delta=-6.0,
        contrast_factor=1.03,
        blur_sigma=0.9,
    ),
)
AUGMENTATION_PLAN_BY_NAME: dict[str, AugmentationSpec] = {
    spec.name: spec for spec in AUGMENTATION_PLAN
}

PHOTOMETRIC_PIVOT = 127.5


def _validate_spec(spec: AugmentationSpec) -> None:
    numeric = (
        spec.rotation_deg,
        spec.scale,
        spec.translate_x_px,
        spec.translate_y_px,
        spec.brightness_delta,
        spec.contrast_factor,
        spec.blur_sigma,
    )
    if not all(math.isfinite(float(value)) for value in numeric):
        raise ValueError(f"augmentation spec contains a non-finite value: {spec.name!r}")
    if float(spec.scale) <= 0.0:
        raise ValueError(f"augmentation scale must be positive: {spec.name!r}")
    if float(spec.contrast_factor) <= 0.0:
        raise ValueError(f"contrast_factor must be positive: {spec.name!r}")
    if float(spec.blur_sigma) < 0.0:
        raise ValueError(f"blur_sigma must be non-negative: {spec.name!r}")


def build_affine_matrix(shape: Sequence[int], spec: AugmentationSpec) -> np.ndarray:
    """Return the single 2x3 matrix used for rotation, scale and translation.

    Positive rotation follows cv2.getRotationMatrix2D (counter-clockwise in
    standard image coordinates); positive translation moves content right or
    down.  Rotation and scale share the image centre ((w-1)/2, (h-1)/2).
    """
    _validate_spec(spec)
    if len(shape) < 2:
        raise ValueError("shape must contain height and width")
    height, width = int(shape[0]), int(shape[1])
    if height <= 0 or width <= 0:
        raise ValueError("image shape must be positive")
    center = ((width - 1) / 2.0, (height - 1) / 2.0)
    matrix = cv2.getRotationMatrix2D(center, float(spec.rotation_deg), float(spec.scale))
    matrix[0, 2] += float(spec.translate_x_px)
    matrix[1, 2] += float(spec.translate_y_px)
    return matrix.astype(np.float64)


def _is_affine_identity(spec: AugmentationSpec) -> bool:
    return (
        float(spec.rotation_deg) == 0.0
        and float(spec.scale) == 1.0
        and float(spec.translate_x_px) == 0.0
        and float(spec.translate_y_px) == 0.0
    )


def _as_uint8_image(value: Any, name: str) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 2-D array")
    if array.dtype != np.uint8:
        raise TypeError(f"{name} must have dtype uint8, got {array.dtype}")
    return array


def _as_binary_mask(value: Any, shape: tuple[int, int], name: str) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != 2 or tuple(array.shape) != tuple(shape):
        raise ValueError(f"{name} must have shape {shape}, got {array.shape}")
    return (array > 0).astype(np.uint8)


def _optional_binary_mask(value: Any, shape: tuple[int, int], name: str) -> np.ndarray:
    if value is None:
        return np.zeros(shape, dtype=np.uint8)
    return _as_binary_mask(value, shape, name)


def _warp_mask(mask: np.ndarray, matrix: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    height, width = shape
    warped = cv2.warpAffine(
        mask.astype(np.uint8),
        matrix,
        (int(width), int(height)),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return (warped > 0).astype(np.uint8)


def warp_binary_mask(mask: np.ndarray, spec: AugmentationSpec) -> np.ndarray:
    """Warp a binary mask with the affine part of ``spec`` (nearest neighbour).

    Useful when a caller combines apply_augmentation with apply_occlusion and
    needs the protected mask to follow the same geometric transformation.
    """
    _validate_spec(spec)
    array = np.asarray(mask)
    if array.ndim != 2:
        raise ValueError("mask must be a 2-D array")
    binary = (array > 0).astype(np.uint8)
    if _is_affine_identity(spec):
        return binary.copy()
    return _warp_mask(binary, build_affine_matrix(array.shape, spec), array.shape)


def _photometric_and_blur(image: np.ndarray, fov_mask: np.ndarray, spec: AugmentationSpec) -> np.ndarray:
    if float(spec.contrast_factor) != 1.0 or float(spec.brightness_delta) != 0.0:
        values = (image.astype(np.float32) - np.float32(PHOTOMETRIC_PIVOT)) * np.float32(
            spec.contrast_factor
        ) + np.float32(PHOTOMETRIC_PIVOT + float(spec.brightness_delta))
        work = np.clip(np.floor(values + np.float32(0.5)), 0.0, 255.0).astype(np.uint8)
    else:
        work = image.copy()
    inside = fov_mask > 0
    work[~inside] = 0
    if float(spec.blur_sigma) > 0.0:
        work = cv2.GaussianBlur(
            work,
            (0, 0),
            sigmaX=float(spec.blur_sigma),
            sigmaY=float(spec.blur_sigma),
            borderType=cv2.BORDER_REFLECT_101,
        )
        work[~inside] = 0
    return work


def apply_augmentation(preprocessed: Mapping[str, Any], spec: AugmentationSpec) -> dict[str, Any]:
    """Return an augmented copy of a preprocessed record without mutating it.

    ``enhanced`` (and, when present, ``green``) use linear-interpolated
    affine warps; ``fov_mask`` and ``vessel_mask`` use nearest-neighbour warps
    and remain binary.  Brightness/contrast and Gaussian blur are applied
    after geometry and only inside the warped FOV.  Other keys are preserved,
    and metadata gains an ``augmentation`` block containing the full spec and
    affine matrix for traceability.
    """
    _validate_spec(spec)
    enhanced = _as_uint8_image(preprocessed["enhanced"], "enhanced")
    shape = tuple(int(value) for value in enhanced.shape)
    fov_source = preprocessed.get("fov_mask")
    if fov_source is None:
        fov = np.zeros(shape, dtype=np.uint8)
    else:
        fov = _as_binary_mask(fov_source, shape, "fov_mask")
    vessel_source = preprocessed.get("vessel_mask")
    if vessel_source is None:
        vessel = np.zeros(shape, dtype=np.uint8)
    else:
        vessel = _as_binary_mask(vessel_source, shape, "vessel_mask")

    if _is_affine_identity(spec):
        warped_enhanced = enhanced.copy()
        warped_fov = fov.copy()
        warped_vessel = vessel.copy()
    else:
        matrix = build_affine_matrix(shape, spec)
        warped_enhanced = cv2.warpAffine(
            enhanced,
            matrix,
            (shape[1], shape[0]),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        warped_fov = _warp_mask(fov, matrix, shape)
        warped_vessel = _warp_mask(vessel, matrix, shape)
    warped_vessel = (warped_vessel & warped_fov).astype(np.uint8)
    augmented = _photometric_and_blur(warped_enhanced, warped_fov, spec)

    result: dict[str, Any] = dict(preprocessed)
    result["enhanced"] = augmented
    result["fov_mask"] = warped_fov.astype(np.uint8, copy=False)
    result["vessel_mask"] = warped_vessel.astype(np.uint8, copy=False)

    green = preprocessed.get("green")
    if isinstance(green, np.ndarray) and green.shape == shape and green.dtype == np.uint8:
        if _is_affine_identity(spec):
            warped_green = green.copy()
        else:
            warped_green = cv2.warpAffine(
                green,
                build_affine_matrix(shape, spec),
                (shape[1], shape[0]),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
        result["green"] = _photometric_and_blur(warped_green, warped_fov, spec)

    base_metadata = preprocessed.get("metadata")
    metadata: dict[str, Any] = dict(base_metadata) if isinstance(base_metadata, Mapping) else {}
    addition: dict[str, Any] = asdict(spec)
    addition.update(
        {
            "affine_matrix": build_affine_matrix(shape, spec).tolist(),
            "rotation_center": [(shape[1] - 1) / 2.0, (shape[0] - 1) / 2.0],
            "order": ["affine", "brightness_contrast", "gaussian_blur"],
            "photometric_pivot": PHOTOMETRIC_PIVOT,
            "interpolation_enhanced": "linear",
            "interpolation_masks": "nearest",
            "border_value": 0,
            "fov_pixels_before": int(fov.sum()),
            "fov_pixels_after": int(warped_fov.sum()),
        }
    )
    metadata["augmentation"] = addition
    result["metadata"] = metadata
    return result


# ---------------------------------------------------------------------------
# Occlusion protection and placement
# ---------------------------------------------------------------------------

OCCLUSION_LEVEL_RANGES: dict[str, tuple[float, float]] = {
    "light": (0.005, 0.010),
    "medium": (0.010, 0.020),
    "strong": (0.020, 0.030),
}
OCCLUSION_ABSOLUTE_MAX_RATIO = 0.03


@dataclass(frozen=True, slots=True)
class ProtectionConfig:
    """Conservative defaults chosen for the 768x768 working images."""

    fov_border_px: int = 12
    density_window_px: int = 31
    density_percentile: float = 95.0
    bifurcation_window_px: int = 41
    bifurcation_percentile: float = 95.0
    bifurcation_dilation_px: int = 20
    optic_margin_px: int = 14
    fovea_radius_px: int = 36
    fire_center_radius_ratio: float = 0.18
    fire_optic_blur_sigma: float = 30.0
    fire_optic_proxy_radius_px: int = 64
    fire_bright_percentile: float = 99.0
    fire_bright_dilation_px: int = 12


DEFAULT_PROTECTION_CONFIG = ProtectionConfig()
FIRE_NO_LANDMARKS = "fire_no_landmarks"


@dataclass(frozen=True, slots=True)
class ProtectionResult:
    """Protected mask plus machine-readable provenance for occlusion metadata."""

    mask: np.ndarray
    fallback: str | None
    annotated: bool
    metadata: Mapping[str, Any]


class OcclusionPlacementError(RuntimeError):
    """Raised when no fully safe rectangle exists at the requested level."""


def _distance_inside_mask(fov: np.ndarray) -> np.ndarray:
    padded = np.pad(fov.astype(np.uint8), 1, mode="constant")
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, 5)
    return distance[1:-1, 1:-1]


def _erode_fov_by_distance(fov: np.ndarray, pixels: int) -> np.ndarray:
    if pixels <= 0:
        return fov.astype(bool).copy()
    distance = _distance_inside_mask(fov)
    return (distance > float(pixels)) & fov.astype(bool)


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask.astype(bool).copy()
    size = int(radius) * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    return cv2.dilate(mask.astype(np.uint8), kernel) > 0


def _skeletonize(mask: np.ndarray) -> np.ndarray:
    """Small dependency-free Zhang-Suen skeletonization (vectorised)."""
    skeleton = (mask > 0).astype(np.uint8)
    if not skeleton.any():
        return skeleton
    for _ in range(1000):
        changed = False
        for step in (0, 1):
            padded = np.pad(skeleton, 1, mode="constant")
            p2 = padded[:-2, 1:-1]
            p3 = padded[:-2, 2:]
            p4 = padded[1:-1, 2:]
            p5 = padded[2:, 2:]
            p6 = padded[2:, 1:-1]
            p7 = padded[2:, :-2]
            p8 = padded[1:-1, :-2]
            p9 = padded[:-2, :-2]
            neighbours = (p2, p3, p4, p5, p6, p7, p8, p9)
            count = sum(neighbour.astype(np.uint8) for neighbour in neighbours)
            transitions = sum(
                ((neighbours[index] == 0) & (neighbours[(index + 1) % 8] == 1)).astype(np.uint8)
                for index in range(8)
            )
            if step == 0:
                conditions = (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                conditions = (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
            remove = (skeleton == 1) & (count >= 2) & (count <= 6) & (transitions == 1) & conditions
            if remove.any():
                skeleton[remove] = 0
                changed = True
        if not changed:
            break
    return skeleton


def _finite_or_none(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _landmark_pair_from_record(
    record: Any,
) -> tuple[tuple[float, float, float, float] | None, tuple[float, float] | None]:
    if record is None:
        return None, None
    if not isinstance(record, Mapping) and hasattr(record, "to_dict"):
        try:
            record = record.to_dict()
        except Exception:
            pass

    optic: tuple[float, float, float, float] | None = None
    fovea: tuple[float, float] | None = None
    if isinstance(record, Mapping):
        if all(key in record for key in ("optic_x0", "optic_y0", "optic_x1", "optic_y1")):
            optic_values = [
                _finite_or_none(record.get(key))
                for key in ("optic_x0", "optic_y0", "optic_x1", "optic_y1")
            ]
            if all(value is not None for value in optic_values):
                optic = tuple(float(value) for value in optic_values)  # type: ignore[arg-type]
        if "fovea_x" in record and "fovea_y" in record:
            fovea_values = [_finite_or_none(record.get("fovea_x")), _finite_or_none(record.get("fovea_y"))]
            if all(value is not None for value in fovea_values):
                fovea = (float(fovea_values[0]), float(fovea_values[1]))  # type: ignore[arg-type]
        if optic is None and isinstance(record.get("optic"), Mapping):
            value = record["optic"]
            optic_values = [_finite_or_none(value.get(key)) for key in ("x0", "y0", "x1", "y1")]
            if all(value is not None for value in optic_values):
                optic = tuple(float(value) for value in optic_values)  # type: ignore[arg-type]
        if fovea is None and isinstance(record.get("fovea"), Mapping):
            value = record["fovea"]
            fovea_values = [_finite_or_none(value.get("x")), _finite_or_none(value.get("y"))]
            if all(value is not None for value in fovea_values):
                fovea = (float(fovea_values[0]), float(fovea_values[1]))  # type: ignore[arg-type]
    else:
        optic_object = getattr(record, "optic", None)
        fovea_object = getattr(record, "fovea", None)
        if optic_object is not None:
            optic_values = [_finite_or_none(getattr(optic_object, key, None)) for key in ("x0", "y0", "x1", "y1")]
            if all(value is not None for value in optic_values):
                optic = tuple(float(value) for value in optic_values)  # type: ignore[arg-type]
        if fovea_object is not None:
            fovea_values = [
                _finite_or_none(getattr(fovea_object, "x", None)),
                _finite_or_none(getattr(fovea_object, "y", None)),
            ]
            if all(value is not None for value in fovea_values):
                fovea = (float(fovea_values[0]), float(fovea_values[1]))  # type: ignore[arg-type]
    if optic is not None and (optic[0] >= optic[2] or optic[1] >= optic[3]):
        optic = None
    return optic, fovea


def _map_normalized(norm: float, original_dim: float, bbox_start: float, bbox_end: float, out_dim: int) -> float:
    return (float(norm) * float(original_dim) - float(bbox_start)) * float(out_dim) / (
        float(bbox_end) - float(bbox_start)
    )


def _landmark_protection(
    metadata: Mapping[str, Any],
    optic: tuple[float, float, float, float],
    fovea: tuple[float, float],
    shape: tuple[int, int],
    config: ProtectionConfig,
) -> tuple[np.ndarray, dict[str, Any]]:
    height, width = shape
    try:
        original_width = float(metadata["original_width"])
        original_height = float(metadata["original_height"])
        bbox_x0 = float(metadata["fov_bbox_x0"])
        bbox_y0 = float(metadata["fov_bbox_y0"])
        bbox_x1 = float(metadata["fov_bbox_x1"])
        bbox_y1 = float(metadata["fov_bbox_y1"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "Vistel landmark mapping needs cache metadata original_width/height and fov_bbox_*"
        ) from exc

    x0_float = _map_normalized(optic[0], original_width, bbox_x0, bbox_x1, width)
    x1_float = _map_normalized(optic[2], original_width, bbox_x0, bbox_x1, width)
    y0_float = _map_normalized(optic[1], original_height, bbox_y0, bbox_y1, height)
    y1_float = _map_normalized(optic[3], original_height, bbox_y0, bbox_y1, height)
    margin = int(config.optic_margin_px)
    ox0 = max(0, int(math.floor(x0_float)) - margin)
    oy0 = max(0, int(math.floor(y0_float)) - margin)
    ox1 = min(width, int(math.ceil(x1_float)) + margin)
    oy1 = min(height, int(math.ceil(y1_float)) + margin)
    optic_zone = np.zeros(shape, dtype=bool)
    if ox1 > ox0 and oy1 > oy0:
        optic_zone[oy0:oy1, ox0:ox1] = True

    fovea_x_float = _map_normalized(fovea[0], original_width, bbox_x0, bbox_x1, width)
    fovea_y_float = _map_normalized(fovea[1], original_height, bbox_y0, bbox_y1, height)
    fovea_clamped = (
        fovea_x_float < 0.0
        or fovea_x_float > width - 1
        or fovea_y_float < 0.0
        or fovea_y_float > height - 1
        or fovea[0] < 0.0
        or fovea[0] > 1.0
        or fovea[1] < 0.0
        or fovea[1] > 1.0
    )
    fovea_x = min(width - 1, max(0, int(round(fovea_x_float))))
    fovea_y = min(height - 1, max(0, int(round(fovea_y_float))))
    fovea_zone = np.zeros(shape, dtype=np.uint8)
    cv2.circle(fovea_zone, (fovea_x, fovea_y), int(config.fovea_radius_px), 1, -1)
    mask = (optic_zone | (fovea_zone > 0)).astype(np.uint8)
    info: dict[str, Any] = {
        "optic_box_preprocessed": [x0_float, y0_float, x1_float, y1_float],
        "optic_protected_box": [ox0, oy0, ox1, oy1],
        "fovea_center_preprocessed": [fovea_x_float, fovea_y_float],
        "fovea_center_px": [fovea_x, fovea_y],
        "fovea_radius_px": int(config.fovea_radius_px),
        "fovea_clamped": bool(fovea_clamped),
        "optic_clamped": bool(x0_float < 0 or y0_float < 0 or x1_float > width or y1_float > height),
    }
    return mask, info


def _fire_fallback_protection(
    fov: np.ndarray,
    enhanced: np.ndarray,
    config: ProtectionConfig,
) -> tuple[np.ndarray, dict[str, Any]]:
    height, width = fov.shape
    distance = _distance_inside_mask(fov)
    center_y, center_x = (int(value) for value in np.unravel_index(int(np.argmax(distance)), distance.shape))
    center_radius = max(1, int(round(float(config.fire_center_radius_ratio) * min(height, width))))
    yy, xx = np.ogrid[:height, :width]
    center_zone = ((yy - center_y) ** 2 + (xx - center_x) ** 2) <= center_radius**2

    inner = _erode_fov_by_distance(fov, int(config.fov_border_px))
    if not inner.any():
        inner = fov.astype(bool)
    enhanced_float = enhanced.astype(np.float32)
    blurred = cv2.GaussianBlur(
        enhanced_float,
        (0, 0),
        sigmaX=float(config.fire_optic_blur_sigma),
        sigmaY=float(config.fire_optic_blur_sigma),
        borderType=cv2.BORDER_REFLECT_101,
    )
    threshold = float(np.percentile(blurred[inner], float(config.fire_bright_percentile)))
    bright_zone = _dilate((blurred >= threshold) & inner, int(config.fire_bright_dilation_px))
    masked_blur = blurred.copy()
    masked_blur[~inner] = -np.inf
    optic_y, optic_x = (int(value) for value in np.unravel_index(int(np.argmax(masked_blur)), masked_blur.shape))
    optic_radius = int(config.fire_optic_proxy_radius_px)
    optic_zone = ((yy - optic_y) ** 2 + (xx - optic_x) ** 2) <= optic_radius**2
    mask = (center_zone | bright_zone | optic_zone).astype(np.uint8)
    info: dict[str, Any] = {
        "fire_center_px": [center_x, center_y],
        "fire_center_radius_px": center_radius,
        "fire_optic_proxy_center_px": [optic_x, optic_y],
        "fire_optic_proxy_radius_px": optic_radius,
        "fire_bright_threshold": threshold,
        "fire_center_pixels": int(center_zone.sum()),
        "fire_optic_proxy_pixels": int(optic_zone.sum()),
        "fire_bright_region_pixels": int(bright_zone.sum()),
    }
    return mask, info


def make_protected_mask(
    preprocessed: Mapping[str, Any],
    record: Any | None = None,
    *,
    config: ProtectionConfig = DEFAULT_PROTECTION_CONFIG,
) -> ProtectionResult:
    """Build the forbidden area in 768x768 coordinates and record its provenance.

    Vistel records must carry the odfovea landmarks (an ImageRecord or an
    index-row mapping with optic_x0/... and fovea_x/y).  FIRE has no such
    annotations, so it uses a conservative proxy fallback and is explicitly
    labelled ``fallback='fire_no_landmarks'``.  In addition to landmarks, the
    mask always combines a FOV border band, high local vessel density and
    skeleton-bifurcation clusters.  The returned object's ``mask`` is the
    uint8 protected mask and can be passed directly to apply_occlusion.
    """
    enhanced = _as_uint8_image(preprocessed["enhanced"], "enhanced")
    shape = tuple(int(value) for value in enhanced.shape)
    fov = _optional_binary_mask(preprocessed.get("fov_mask"), shape, "fov_mask")
    vessel = _optional_binary_mask(preprocessed.get("vessel_mask"), shape, "vessel_mask")
    metadata_source = preprocessed.get("metadata")
    metadata: dict[str, Any] = dict(metadata_source) if isinstance(metadata_source, Mapping) else {}
    dataset = str(metadata.get("dataset", "")).lower()
    optic, fovea = _landmark_pair_from_record(record)
    has_landmarks = optic is not None and fovea is not None

    if has_landmarks:
        fallback: str | None = None
        annotated = True
    elif dataset == "fire":
        fallback = FIRE_NO_LANDMARKS
        annotated = False
    elif dataset == "vistel":
        raise ValueError("Vistel protection requires optic/fovea landmarks; pass the index row or ImageRecord")
    else:
        raise ValueError("cannot pick a safe protection fallback: dataset is not 'fire' and no landmarks were given")

    fov_bool = fov.astype(bool)
    fov_pixels = int(fov_bool.sum())
    if fov_pixels == 0:
        info: dict[str, Any] = {
            "fallback": fallback,
            "annotated": annotated,
            "fov_pixels": 0,
            "protected_pixels": int(shape[0] * shape[1]),
            "protected_ratio_of_fov": None,
            "components": {"protected": int(shape[0] * shape[1])},
            "parameters": asdict(config),
        }
        return ProtectionResult(np.ones(shape, dtype=np.uint8), fallback, annotated, info)

    border_zone = fov_bool & ~_erode_fov_by_distance(fov_bool, int(config.fov_border_px))

    local_density = cv2.boxFilter(
        vessel.astype(np.float32),
        cv2.CV_32F,
        (int(config.density_window_px), int(config.density_window_px)),
        normalize=True,
        borderType=cv2.BORDER_CONSTANT,
    )
    density_values = local_density[fov_bool]
    density_threshold = max(
        float(np.percentile(density_values, float(config.density_percentile))),
        float(density_values.mean() + density_values.std()),
    )
    density_zone = (local_density > density_threshold) & fov_bool

    skeleton = _skeletonize(vessel)
    neighbours = cv2.filter2D(
        skeleton,
        cv2.CV_16S,
        np.ones((3, 3), dtype=np.uint8),
        borderType=cv2.BORDER_CONSTANT,
    ) - skeleton.astype(np.int16)
    branch_points = ((skeleton > 0) & (neighbours >= 3)).astype(np.uint8)
    component_count, _labels, _stats, centroids = cv2.connectedComponentsWithStats(
        branch_points, connectivity=8
    )
    centroids_mask = np.zeros(shape, dtype=np.uint8)
    for index in range(1, component_count):
        center_x = int(round(float(centroids[index][0])))
        center_y = int(round(float(centroids[index][1])))
        centroids_mask[center_y, center_x] = 1
    window = int(config.bifurcation_window_px)
    branch_density = cv2.boxFilter(
        centroids_mask.astype(np.float32),
        cv2.CV_32F,
        (window, window),
        normalize=True,
        borderType=cv2.BORDER_CONSTANT,
    ) * float(window * window)
    branch_threshold = float(np.percentile(branch_density[fov_bool], float(config.bifurcation_percentile)))
    branch_core = (branch_density > branch_threshold) & fov_bool
    branch_zone = _dilate(branch_core, int(config.bifurcation_dilation_px))

    landmark_zone = np.zeros(shape, dtype=np.uint8)
    landmark_info: dict[str, Any] = {}
    if annotated:
        assert optic is not None and fovea is not None
        landmark_zone, landmark_info = _landmark_protection(metadata, optic, fovea, shape, config)
    fire_zone = np.zeros(shape, dtype=np.uint8)
    fire_info: dict[str, Any] = {}
    if fallback == FIRE_NO_LANDMARKS:
        fire_zone, fire_info = _fire_fallback_protection(fov_bool, enhanced, config)

    protected = (border_zone | density_zone | branch_zone | (landmark_zone > 0) | (fire_zone > 0)).astype(np.uint8)
    components = {
        "fov_border": int(border_zone.sum()),
        "high_vessel_density": int(density_zone.sum()),
        "bifurcation_cluster": int(branch_zone.sum()),
        "landmark": int((landmark_zone > 0).sum()),
        "fire_center": int(fire_info.get("fire_center_pixels", 0)),
        "fire_optic_proxy": int(fire_info.get("fire_optic_proxy_pixels", 0)),
        "fire_bright_region": int(fire_info.get("fire_bright_region_pixels", 0)),
        "protected": int(protected.sum()),
    }

    info = {
        "fallback": fallback,
        "annotated": annotated,
        "fov_pixels": fov_pixels,
        "protected_pixels": int(protected.sum()),
        "protected_ratio_of_fov": float(protected.sum() / fov_pixels),
        "components": components,
        "density_threshold": density_threshold,
        "branch_threshold": branch_threshold,
        "parameters": asdict(config),
    }
    info.update(landmark_info)
    info.update(fire_info)
    if not annotated:
        info.setdefault("optic_protected_box", None)
        info.setdefault("fovea_center_px", None)
    return ProtectionResult(protected, fallback, annotated, info)


# ---------------------------------------------------------------------------
# Occlusion placement
# ---------------------------------------------------------------------------

_OCCLUSION_ASPECT_RATIOS: tuple[float, ...] = (1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 0.8, 0.667, 0.5, 0.4, 0.25)


def _candidate_dimensions(
    target_px: int, low_px: int, high_px: int, height: int, width: int
) -> list[tuple[int, int]]:
    dimensions: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for aspect in _OCCLUSION_ASPECT_RATIOS:
        base_height = max(1, int(round(math.sqrt(float(target_px) / aspect))))
        for dh in (0, -1, 1, -2, 2, -3, 3):
            candidate_height = base_height + dh
            if candidate_height < 1 or candidate_height > height:
                continue
            base_width = max(1, int(round(float(target_px) / candidate_height)))
            for dw in (0, -1, 1, -2, 2):
                candidate_width = base_width + dw
                if candidate_width < 1 or candidate_width > width:
                    continue
                area = candidate_height * candidate_width
                pair = (candidate_height, candidate_width)
                if low_px <= area <= high_px and pair not in seen:
                    seen.add(pair)
                    dimensions.append(pair)
    return dimensions


def _largest_safe_rectangle(safe: np.ndarray) -> tuple[int, tuple[int, int, int, int] | None]:
    height, width = safe.shape
    heights = [0] * width
    best_area = 0
    best_box: tuple[int, int, int, int] | None = None
    for y in range(height):
        row = safe[y].tolist()
        for x in range(width):
            heights[x] = heights[x] + 1 if row[x] else 0
        stack: list[tuple[int, int]] = []
        for x in range(width + 1):
            current = heights[x] if x < width else 0
            start = x
            while stack and stack[-1][1] > current:
                left, stack_height = stack.pop()
                area = stack_height * (x - left)
                if area > best_area:
                    best_area = area
                    best_box = (left, y - stack_height + 1, x - left, stack_height)
                start = left
            if not stack or stack[-1][1] < current:
                stack.append((start, current))
    return best_area, best_box


def _subrectangle_dimensions(
    max_height: int, max_width: int, low_px: int, high_px: int, target_px: int
) -> tuple[int, int] | None:
    best: tuple[int, int] | None = None
    best_score: int | None = None
    for candidate_height in range(1, max_height + 1):
        minimum_width = max(1, math.ceil(low_px / candidate_height))
        maximum_width = min(max_width, high_px // candidate_height)
        if minimum_width > maximum_width:
            continue
        candidate_width = min(maximum_width, max(minimum_width, int(round(target_px / candidate_height))))
        score = abs(candidate_height * candidate_width - target_px)
        if best_score is None or score < best_score:
            best_score = score
            best = (candidate_height, candidate_width)
    return best


def _choose_rectangle(
    safe: np.ndarray,
    low_px: int,
    high_px: int,
    target_px: int,
    rng: np.random.Generator,
) -> tuple[int, int, int, int]:
    height, width = safe.shape
    integral = cv2.integral(safe.astype(np.uint8))
    for candidate_height, candidate_width in _candidate_dimensions(target_px, low_px, high_px, height, width):
        area = candidate_height * candidate_width
        sums = (
            integral[candidate_height:, candidate_width:]
            - integral[:-candidate_height, candidate_width:]
            - integral[candidate_height:, :-candidate_width]
            + integral[:-candidate_height, :-candidate_width]
        )
        valid = sums == area
        if valid.any():
            rows, columns = np.nonzero(valid)
            chosen = int(rng.integers(0, rows.size))
            return int(columns[chosen]), int(rows[chosen]), int(candidate_width), int(candidate_height)

    # Robust fallback: find one maximal all-safe rectangle, then pick a random
    # subrectangle whose area is inside the allowed band.
    best_area, box = _largest_safe_rectangle(safe)
    if box is None or best_area < low_px:
        raise OcclusionPlacementError("no all-safe occlusion rectangle fits the allowed area band")
    box_x, box_y, box_width, box_height = box
    dims = _subrectangle_dimensions(box_height, box_width, low_px, high_px, target_px)
    if dims is None:
        raise OcclusionPlacementError("no subrectangle of the largest safe rectangle fits the allowed area band")
    sub_height, sub_width = dims
    offset_y = int(rng.integers(0, box_height - sub_height + 1))
    offset_x = int(rng.integers(0, box_width - sub_width + 1))
    return box_x + offset_x, box_y + offset_y, sub_width, sub_height


def _unpack_protection(
    protected_mask: Any,
) -> tuple[Any, str | None, bool | None, dict[str, Any] | None]:
    if isinstance(protected_mask, ProtectionResult):
        return protected_mask.mask, protected_mask.fallback, protected_mask.annotated, dict(protected_mask.metadata)
    if isinstance(protected_mask, Mapping):
        if "mask" in protected_mask or "protected_mask" in protected_mask:
            mask = protected_mask["mask"] if "mask" in protected_mask else protected_mask["protected_mask"]
            return (
                mask,
                protected_mask.get("fallback"),
                protected_mask.get("annotated"),
                protected_mask.get("metadata"),
            )
        raise TypeError("protected_mask mapping must contain a 'mask' or 'protected_mask' entry")
    return protected_mask, None, None, None


def apply_occlusion(
    preprocessed: Mapping[str, Any],
    target_area_ratio: float,
    protected_mask: Any,
    rng_seed: int,
    level_name: str,
    *,
    fallback: str | None = None,
) -> dict[str, Any]:
    """Apply one controlled, axis-aligned occlusion rectangle and return a new record.

    The rectangle is chosen from the area band for ``level_name`` (D014) and
    is constrained to lie entirely in the FOV and outside protected_mask.
    ``target_area_ratio`` is the requested ratio inside that band; if no exact
    target-sized rectangle is available the search may pick another area from
    the same band.  Placement is deterministic for (record, level, rng_seed).
    """
    enhanced = _as_uint8_image(preprocessed["enhanced"], "enhanced")
    shape = tuple(int(value) for value in enhanced.shape)
    fov_source = preprocessed.get("fov_mask")
    fov = _optional_binary_mask(fov_source, shape, "fov_mask")
    vessel = _optional_binary_mask(preprocessed.get("vessel_mask"), shape, "vessel_mask")

    normalized_level = str(level_name).strip().lower()
    if normalized_level not in OCCLUSION_LEVEL_RANGES:
        raise ValueError(
            f"unknown occlusion level_name {level_name!r}; expected one of {sorted(OCCLUSION_LEVEL_RANGES)}"
        )
    low_ratio, high_ratio = OCCLUSION_LEVEL_RANGES[normalized_level]
    high_ratio = min(high_ratio, OCCLUSION_ABSOLUTE_MAX_RATIO)
    target = float(target_area_ratio)
    if not math.isfinite(target):
        raise ValueError("target_area_ratio must be finite")
    if target < low_ratio - 1e-12 or target > high_ratio + 1e-12:
        raise ValueError(
            f"target_area_ratio {target} is outside the {normalized_level} band [{low_ratio}, {high_ratio}]"
        )
    target = min(high_ratio, max(low_ratio, target))

    plain_mask, protection_fallback, protection_annotated, protection_metadata = _unpack_protection(protected_mask)
    protected_bool = _as_binary_mask(plain_mask, shape, "protected_mask").astype(bool)
    fov_bool = fov.astype(bool)
    fov_pixels = int(fov_bool.sum())
    if fov_pixels == 0:
        raise OcclusionPlacementError("cannot place an occlusion: fov_mask has no foreground pixels")

    low_px = max(1, int(math.ceil(low_ratio * fov_pixels - 1e-12)))
    high_px = min(
        int(math.floor(high_ratio * fov_pixels + 1e-12)),
        int(math.floor(OCCLUSION_ABSOLUTE_MAX_RATIO * fov_pixels + 1e-12)),
    )
    if low_px > high_px:
        raise OcclusionPlacementError(
            f"FOV of {fov_pixels} pixels cannot host the {normalized_level} area band [{low_ratio}, {high_ratio}]"
        )
    target_px = min(high_px, max(low_px, int(round(target * fov_pixels))))
    seed = int(rng_seed)
    rng = np.random.default_rng(abs(seed))
    safe = fov_bool & ~protected_bool
    try:
        x0, y0, box_width, box_height = _choose_rectangle(safe, low_px, high_px, target_px, rng)
    except OcclusionPlacementError as exc:
        raise OcclusionPlacementError(
            f"no legal occlusion rectangle for level={normalized_level!r}, fov_pixels={fov_pixels}, "
            f"target_area_ratio={target}, allowed_pixels=[{low_px}, {high_px}]: {exc}"
        ) from exc

    occlusion_mask = np.zeros(shape, dtype=np.uint8)
    occlusion_mask[y0 : y0 + box_height, x0 : x0 + box_width] = 1
    occlusion_bool = occlusion_mask.astype(bool)
    area_pixels = int(occlusion_mask.sum())
    overlap = int(np.count_nonzero(occlusion_bool & protected_bool))
    in_fov = int(np.count_nonzero(occlusion_bool & fov_bool))
    in_fov_ratio = float(in_fov / max(area_pixels, 1))
    if overlap != 0 or in_fov != area_pixels:
        raise RuntimeError("internal occlusion placement error: candidate overlaps a forbidden pixel")
    actual_ratio = float(area_pixels / fov_pixels)
    if not (low_ratio - 1e-12 <= actual_ratio <= high_ratio + 1e-12) or actual_ratio > 0.03 + 1e-12:
        raise RuntimeError("internal occlusion placement error: candidate area escaped the level band")

    result: dict[str, Any] = dict(preprocessed)
    occluded_enhanced = enhanced.copy()
    occluded_enhanced[occlusion_bool] = 0
    result["enhanced"] = occluded_enhanced
    occluded_vessel = vessel.copy()
    occluded_vessel[occlusion_bool] = 0
    result["vessel_mask"] = occluded_vessel
    if fov_source is not None:
        result["fov_mask"] = np.asarray(fov_source).copy()
    else:
        result["fov_mask"] = fov.copy()
    green = preprocessed.get("green")
    if isinstance(green, np.ndarray) and green.shape == shape and green.dtype == np.uint8:
        occluded_green = green.copy()
        occluded_green[occlusion_bool] = 0
        result["green"] = occluded_green
    result["occlusion_mask"] = occlusion_mask

    fallback_value = protection_fallback if protection_fallback is not None else fallback
    if protection_metadata is None:
        protection_metadata = {}
    occlusion_info: dict[str, Any] = {
        "level": normalized_level,
        "target_area_ratio": float(target),
        "area_ratio": actual_ratio,
        "area_pixels": area_pixels,
        "fov_pixels": fov_pixels,
        "allowed_area_ratio": [float(low_ratio), float(high_ratio)],
        "x0": int(x0),
        "y0": int(y0),
        "w": int(box_width),
        "h": int(box_height),
        "center": [x0 + box_width / 2.0, y0 + box_height / 2.0],
        "protected_overlap": overlap,
        "in_fov_ratio": in_fov_ratio,
        "rng_seed": seed,
        "fallback": fallback_value,
        "annotated": protection_annotated,
        "shape": "rectangle",
    }
    if protection_metadata:
        occlusion_info["protection"] = protection_metadata
    original_metadata = preprocessed.get("metadata")
    new_metadata: dict[str, Any] = dict(original_metadata) if isinstance(original_metadata, Mapping) else {}
    new_metadata["occlusion"] = occlusion_info
    new_metadata.update(occlusion_info)
    result["metadata"] = new_metadata
    return result