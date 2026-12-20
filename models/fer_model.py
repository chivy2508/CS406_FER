"""Unified FER classifier. CBAM is the sole structural difference within each pair."""
from torch import nn
from .cbam import CBAM


class FERModel(nn.Module):
    def __init__(self, backbone, *, model_id, backbone_name, settings, with_cbam,
                 cbam_config, num_classes, weights_source):
        super().__init__()
        self.model_id = model_id
        self.backbone_name = backbone_name
        self.with_cbam = with_cbam
        self.weights_source = weights_source
        self.settings = settings
        self.backbone = backbone
        self.feature_channels = int(settings["channels"])
        self.num_classes = int(num_classes)
        self.gap = nn.AdaptiveAvgPool2d(1)
        # Construct and initialize the classifier BEFORE CBAM consumes RNG.
        # Therefore both models in a pair get the identical initial shared weights.
        head = settings["head"]
        norm = nn.BatchNorm1d(self.feature_channels) if head["norm"] == "batch" else nn.LayerNorm(self.feature_channels)
        activation = nn.SiLU() if head["activation"] == "silu" else nn.GELU()
        self.classifier = nn.Sequential(
            nn.Flatten(1), norm,
            nn.Linear(self.feature_channels, head["hidden"], bias=False),
            activation, nn.Dropout(head["dropout"]),
            nn.Linear(head["hidden"], num_classes),
        )
        for layer in self.classifier.modules():
            if isinstance(layer, nn.Linear):
                nn.init.trunc_normal_(layer.weight, std=0.02)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
        self.attention = CBAM(self.feature_channels, cbam_config["reduction"],
                              cbam_config["spatial_kernel"]) if with_cbam else nn.Identity()
        self.stage = None
        self.set_stage(1)

    def extract_features(self, x):
        """Pre-attention feature map; same target position for pairwise Grad-CAM."""
        return self.backbone(x)

    def forward_features(self, x):
        return self.attention(self.extract_features(x))

    def forward(self, x):
        return self.classifier(self.gap(self.forward_features(x)))

    def gradcam_target_layer(self):
        return self.backbone[-1]

    def set_stage(self, stage):
        """1=head/CBAM; 2=tail/head/CBAM; 3=all. Keep frozen modules in eval."""
        if stage not in (1, 2, 3):
            raise ValueError("stage must be 1, 2 or 3")
        self.stage = stage
        layers = list(self.backbone.children())
        tail = self.settings["stage2_unfreeze_last"]
        for i, module in enumerate(layers):
            trainable = stage == 3 or (stage == 2 and i >= len(layers) - tail)
            for param in module.parameters():
                param.requires_grad_(trainable)
                # Discard stale grads in freeze/unfreeze transitions.
                param.grad = None
        for module in (self.attention, self.classifier):
            for param in module.parameters():
                param.requires_grad_(True)
                param.grad = None
        self.train(self.training)
        return self

    def train(self, mode=True):
        # model.train() normally flips every BatchNorm/StochasticDepth into train mode.
        # Explicitly undo it for frozen backbone modules, including their buffers.
        super().train(mode)
        if mode and self.stage == 1:
            self.backbone.eval()
        elif mode and self.stage == 2:
            layers = list(self.backbone.children())
            for module in layers[:-self.settings["stage2_unfreeze_last"]]:
                module.eval()
        return self

    def optimizer_groups(self):
        """Exactly one optimizer group per nonempty trainable component."""
        rates = self.settings["learning_rates"][str(self.stage)]
        groups = []
        for name, module, lr_key in [
            ("backbone", self.backbone, "backbone"),
            ("classifier", self.classifier, "head"),
            ("cbam", self.attention, "head"),
        ]:
            params = [p for p in module.parameters() if p.requires_grad]
            if params:
                groups.append({"params": params, "lr": rates[lr_key], "name": name})
        expected = {id(p) for p in self.parameters() if p.requires_grad}
        actual = [id(p) for group in groups for p in group["params"]]
        if len(actual) != len(set(actual)) or set(actual) != expected:
            raise RuntimeError("Optimizer groups do not exactly cover trainable parameters.")
        return groups

    def parameter_summary(self):
        modules = {"backbone": self.backbone, "classifier": self.classifier, "cbam": self.attention}
        return {
            "total": sum(p.numel() for p in self.parameters()),
            "trainable": sum(p.numel() for p in self.parameters() if p.requires_grad),
            **{name: sum(p.numel() for p in module.parameters()) for name, module in modules.items()},
        }
