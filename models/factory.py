"""Deterministic model construction; smoke tests never download pretrained weights."""
import json
from pathlib import Path
import torch
from torchvision import models as tv
from .fer_model import FERModel

MODEL_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "architecture.json"
MODEL_IDS = ("M01", "M02", "M03", "M04", "M05", "M06")

BACKBONES = {
    "efficientnet_b2": (tv.efficientnet_b2, tv.EfficientNet_B2_Weights),
    "convnext_tiny": (tv.convnext_tiny, tv.ConvNeXt_Tiny_Weights),
    "convnext_small": (tv.convnext_small, tv.ConvNeXt_Small_Weights),
}


def load_architecture(config_path=MODEL_CONFIG):
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    if tuple(config["models"]) != MODEL_IDS or config["num_classes"] != 7:
        raise ValueError("Invalid six-model experiment configuration.")
    for i in range(0, 6, 2):
        baseline, cbam = (config["models"][m] for m in MODEL_IDS[i:i+2])
        if baseline["backbone"] != cbam["backbone"] or baseline["cbam"] or not cbam["cbam"]:
            raise ValueError("Invalid Baseline/CBAM model pair.")
    return config


def build_model(model_id, *, pretrained=True, seed=42, local_weights=None, config=None):
    """Build on CPU. local_weights is an official full ImageNet state_dict, not a FER checkpoint.
    For true independent FER runs always start from the same ImageNet weights within each pair.
    """
    config = load_architecture() if config is None else config
    model_id = model_id.upper()
    if model_id not in MODEL_IDS:
        raise ValueError(f"Invalid model ID: {model_id}; choose from {MODEL_IDS}")
    if not pretrained and local_weights is not None:
        raise ValueError("local_weights requires pretrained=True.")
    if seed < 0:
        raise ValueError("seed must be nonnegative.")
    spec = config["models"][model_id]
    name = spec["backbone"]
    settings = config["backbones"][name]
    builder, weights_enum = BACKBONES[name]
    weights = getattr(weights_enum, settings["weights"]) if pretrained and local_weights is None else None
    # Isolate construction RNG from train shuffle/dropout and other model builds.
    # CPU-only seed avoids unintentionally altering CUDA RNG.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        original = builder(weights=weights)
        if local_weights is not None:
            # Only load trusted, official full ImageNet state dictionaries.
            state = torch.load(Path(local_weights), map_location="cpu", weights_only=True)
            original.load_state_dict(state, strict=True)
            source = f"local:{settings['weights']}"
        else:
            source = settings["weights"] if pretrained else "random_initialization"
        features = original.features
        if len(features) != settings["feature_modules"]:
            raise RuntimeError(f"Unexpected feature module count for {name}")
        # Ensure identical head initialization even when different weight-loading routes are used.
        torch.random.default_generator.manual_seed(seed + 1)
        model = FERModel(features, model_id=model_id, backbone_name=name, settings=settings,
                         with_cbam=spec["cbam"], cbam_config=config["cbam"],
                         num_classes=config["num_classes"], weights_source=source)
    return model
