"""Optional QIA projection adapter implemented with PyTorch."""

import torch
import torch.nn as nn


class QIAProjection(nn.Module):
    """
    Optional additive projection adapter.

    output = base_layer(x) + readout(features(x))

    The adapter is separate from the QIQ matrix quantizer.
    Its readout is initialized to zero and must be trained
    before it can learn a non-zero correction.
    """

    def __init__(
        self,
        base_layer: nn.Module,
        feature_dim: int = 8,
        seed: int = 42
    ):
        super().__init__()

        if not hasattr(base_layer, "in_features"):
            raise ValueError(
                "base_layer must expose in_features."
            )

        if not hasattr(base_layer, "out_features"):
            raise ValueError(
                "base_layer must expose out_features."
            )

        if feature_dim < 1:
            raise ValueError(
                "feature_dim must be positive."
            )

        self.base_layer = base_layer
        self.feature_dim = int(feature_dim)

        in_features = base_layer.in_features
        out_features = base_layer.out_features

        device = base_layer.weight.device
        dtype = base_layer.weight.dtype

        generator = torch.Generator(
            device="cpu"
        ).manual_seed(seed)

        projection = (
            torch.randn(
                in_features,
                feature_dim,
                generator=generator
            )
            / (in_features ** 0.5)
        )

        phase = (
            2 * torch.pi
            * torch.rand(
                feature_dim,
                generator=generator
            )
        )

        self.register_buffer(
            "random_projection",
            projection.to(device=device, dtype=dtype)
        )

        self.register_buffer(
            "random_phase",
            phase.to(device=device, dtype=dtype)
        )

        self.readout = nn.Linear(
            2 * feature_dim,
            out_features,
            bias=False,
            device=device,
            dtype=dtype
        )

        nn.init.zeros_(self.readout.weight)

    def forward(self, x):
        base_output = self.base_layer(x)

        projection = self.random_projection.to(
            device=x.device,
            dtype=x.dtype
        )

        phase = self.random_phase.to(
            device=x.device,
            dtype=x.dtype
        )

        z = x @ projection + phase

        features = torch.cat(
            [torch.sin(z), torch.cos(z)],
            dim=-1
        )

        correction = self.readout(
            features.to(self.readout.weight.dtype)
        )

        return base_output + correction.to(
            base_output.dtype
        )
