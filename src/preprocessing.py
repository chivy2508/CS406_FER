"""Four controlled image-processing pipelines plus train-only augmentation."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
import cv2

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "preprocessing.json"
PIPELINES = ("P01", "P02", "P03", "P04")


def load_config(path=CONFIG_PATH):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class ImageProcessor:
    """Deterministic preprocessing; output uint8 RGB HWC of common size."""

    def __init__(self, pipeline, config=None):
        if pipeline not in PIPELINES:
            raise ValueError(f"Unknown pipeline: {pipeline}")
        self.pipeline = pipeline
        self.config = config if config is not None else load_config()
        self.size = int(self.config["image_size"])

    def __call__(self, image):
        arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
        if self.pipeline == "P01":
            rgb = arr
        elif self.pipeline in ("P02", "P03"):
            gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
            if self.pipeline == "P03":
                gray = self._clahe(gray)
            rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        else:
            lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
            lightness, a, b = cv2.split(lab)
            rgb = cv2.cvtColor(cv2.merge((self._clahe(lightness), a, b)), cv2.COLOR_LAB2RGB)
        # CLAHE occurs at native resolution, then resize for the common backbone input.
        return np.asarray(Image.fromarray(rgb).resize(
            (self.size, self.size), Image.Resampling.BICUBIC
        ), dtype=np.uint8).copy()

    def _clahe(self, channel):
        settings = self.config["clahe"]
        clahe = cv2.createCLAHE(clipLimit=float(settings["clip_limit"]),
                               tileGridSize=tuple(settings["tile_grid_size"]))
        return clahe.apply(channel)


def gamma_correct(rgb, gamma):
    """I_out=255*(I_in/255)^gamma; gamma<1 brightens."""
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("Gamma must be positive and finite.")
    lut = np.rint(255 * (np.arange(256, dtype=np.float64) / 255) ** gamma).astype(np.uint8)
    return lut[rgb]


def augment(rgb, rng, settings):
    """All random operations use a caller-owned RNG; no global training RNG."""
    arr = rgb.copy()
    h, w = arr.shape[:2]
    if rng.random() < settings["horizontal_flip_probability"]:
        arr = np.ascontiguousarray(arr[:, ::-1, :])
    angle = rng.uniform(-settings["rotation_degrees"], settings["rotation_degrees"])
    scale = rng.uniform(*settings["scale_range"])
    shift = settings["translation_fraction"]
    matrix = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), float(angle), float(scale))
    matrix[0, 2] += rng.uniform(-shift, shift) * w
    matrix[1, 2] += rng.uniform(-shift, shift) * h
    arr = cv2.warpAffine(arr, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    # Brightness and contrast factors identical in definition for all pipelines.
    x = arr.astype(np.float32)
    brightness = rng.uniform(*settings["brightness_factor_range"])
    contrast = rng.uniform(*settings["contrast_factor_range"])
    center = float(cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY).mean())
    x = np.clip((x - center) * contrast + center, 0, 255)
    arr = np.rint(np.clip(x * brightness, 0, 255)).astype(np.uint8)
    if rng.random() < settings["gamma_probability"]:
        arr = gamma_correct(arr, float(rng.uniform(*settings["gamma_range"])))
    if rng.random() < settings["erasing_probability"]:
        for _ in range(10):
            area = h * w * rng.uniform(*settings["erasing_area_fraction"])
            aspect = np.exp(rng.uniform(*np.log(settings["erasing_aspect_ratio"])))
            ew, eh = round(np.sqrt(area * aspect)), round(np.sqrt(area / aspect))
            if 0 < ew <= w and 0 < eh <= h:
                x0, y0 = rng.integers(0, w - ew + 1), rng.integers(0, h - eh + 1)
                arr[y0:y0 + eh, x0:x0 + ew, :] = 0
                break
    return np.ascontiguousarray(arr)


def normalize(rgb, config=None):
    config = config if config is not None else load_config()
    mean = np.asarray(config["normalization"]["mean"], dtype=np.float32)
    std = np.asarray(config["normalization"]["std"], dtype=np.float32)
    out = ((rgb.astype(np.float32) / 255 - mean) / std).transpose(2, 0, 1)
    return np.ascontiguousarray(out, dtype=np.float32)


def denormalize(chw, config=None):
    config = config if config is not None else load_config()
    mean = np.asarray(config["normalization"]["mean"], dtype=np.float32)
    std = np.asarray(config["normalization"]["std"], dtype=np.float32)
    return np.rint(np.clip(chw.transpose(1, 2, 0) * std + mean, 0, 1) * 255).astype(np.uint8)
