"""CAVIC-Net segmentation network."""

from __future__ import annotations

from hashlib import sha256

import torch
import torch.nn as nn
import torch.nn.functional as functional

from .prior import VesselPriorEncoder
from .swinv2 import CAVIC_CHANNELS, SwinV2Encoder


class DoubleConv(nn.Sequential):
    """B,C,H,W -> B,out_channels,H,W, with two 3x3 convolutions."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class UpBlock(nn.Module):
    """Upsample decoder feature to a skip feature's H,W, concatenate, then fuse."""

    def __init__(self, low_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.fuse = DoubleConv(low_channels + skip_channels, out_channels)

    def forward(self, low: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        assert low.ndim == skip.ndim == 4
        resized = functional.interpolate(low, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat((resized, skip), dim=1))


class PriorFusion(nn.Module):
    def __init__(self, image_channels: int, prior_channels: int):
        super().__init__()
        hidden = min(128, image_channels)
        self.delta = nn.Sequential(
            nn.Conv2d(image_channels + prior_channels, hidden, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, image_channels, 1, bias=False),
        )

    def forward(self, image_feature: torch.Tensor, prior_feature: torch.Tensor) -> torch.Tensor:
        assert image_feature.shape[0] == prior_feature.shape[0]
        assert image_feature.shape[-2:] == prior_feature.shape[-2:]
        return image_feature + self.delta(torch.cat((image_feature, prior_feature), dim=1))


class UNetDecoder(nn.Module):
    def __init__(
        self, encoder_channels: tuple[int, int, int, int], decoder_channels: tuple[int, int, int, int]
    ):
        super().__init__()
        d4, d3, d2, d1 = decoder_channels
        c1, c2, c3, c4 = encoder_channels
        self.bridge = DoubleConv(c4, d4)
        self.up3 = UpBlock(d4, c3, d3)
        self.up2 = UpBlock(d3, c2, d2)
        self.up1 = UpBlock(d2, c1, d1)
        self.final = DoubleConv(d1, d1)

    def forward(self, features: list[torch.Tensor], output_size: tuple[int, int]) -> torch.Tensor:
        if len(features) != 4:
            raise ValueError("Decoder requires four features")
        f1, f2, f3, f4 = features
        x = self.up1(self.up2(self.up3(self.bridge(f4), f3), f2), f1)
        x = functional.interpolate(x, size=output_size, mode="bilinear", align_corners=False)
        return self.final(x)


_LEGACY_HEAD_ID = "19cb52aec2dc96c6c5de811e6fef67fc411b8008208d876cfc103284e2c07094"


def _load_legacy_head(module, state, prefix, *args):
    roots = {key[len(prefix):].partition(".")[0] for key in state if key.startswith(prefix)}
    for root in roots:
        if sha256(root.encode()).hexdigest() != _LEGACY_HEAD_ID:
            continue
        for name in module.context_head.state_dict():
            old = f"{prefix}{root}.{name}"
            new = f"{prefix}context_head.{name}"
            if old in state and new not in state:
                state[new] = state.pop(old)


class CrossTopoAVOD(nn.Module):
    """Separate A/V and optic disc logits with auxiliary heads."""

    def __init__(self, rlad_weights=None, input_size=1024):
        super().__init__()
        self.input_size = input_size
        self.use_vessel_prior = True
        self.use_skeleton_head = True
        self.use_crossing_head = True
        self.context_depth = 2
        self.encoder = SwinV2Encoder(rlad_weights)
        channels = CAVIC_CHANNELS
        decoder_channels = (256, 128, 64, 32)
        self.av_decoder = UNetDecoder(channels, decoder_channels)
        self.od_decoder = UNetDecoder(channels, decoder_channels)
        width = decoder_channels[-1]
        self.artery_head = nn.Conv2d(width, 1, 1)
        self.vein_head = nn.Conv2d(width, 1, 1)
        self.od_head = nn.Conv2d(width, 1, 1)
        if self.use_vessel_prior:
            self.prior_encoder = VesselPriorEncoder()
            self.fusions = nn.ModuleList(
                PriorFusion(c, p) for c, p in zip(channels, self.prior_encoder.widths)
            )
        if self.use_skeleton_head:
            self.skeleton_head = nn.Sequential(
                nn.Conv2d(width + 1, 32, 3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, 1, 1),
            )
        if self.context_depth:
            self.topology_fusion = nn.Sequential(
                nn.Conv2d(width + 5, 64, 3, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 32, 3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
            )
            self.context_head = nn.Sequential(
                nn.Conv2d(34, 32, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, 2, 3, padding=1),
            )
            nn.init.zeros_(self.context_head[-1].weight)
            nn.init.zeros_(self.context_head[-1].bias)
            self.register_load_state_dict_pre_hook(_load_legacy_head)
        if self.use_crossing_head:
            self.crossing_head = nn.Sequential(
                nn.Conv2d(width + 4, 32, 3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, 1, 1),
            )

    def forward(
        self, image: torch.Tensor, vessel_prior: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        assert image.ndim == 4 and image.shape[1] == 3
        assert image.shape[-2:] == (self.input_size, self.input_size)
        features = self.encoder(image)
        if self.use_vessel_prior:
            if vessel_prior is None or vessel_prior.shape != (
                image.shape[0],
                1,
                self.input_size,
                self.input_size,
            ):
                raise ValueError("Vessel prior must match B,1,H,W image geometry")
            if not torch.isfinite(vessel_prior).all():
                raise ValueError("Non-finite vessel prior")
            prior_features = self.prior_encoder(vessel_prior)
            fused = [
                module(feature, prior)
                for module, feature, prior in zip(self.fusions, features, prior_features)
            ]
            prior = vessel_prior.float()
        else:
            fused = features
            prior = image.new_zeros((image.shape[0], 1, self.input_size, self.input_size))
        av = self.av_decoder(fused, image.shape[-2:])
        od = self.od_decoder(features, image.shape[-2:])
        a_logit = self.artery_head(av)
        v_logit = self.vein_head(av)
        output = {"artery": a_logit, "vein": v_logit, "optic_disc": self.od_head(od)}
        skeleton_prob = torch.zeros_like(a_logit)
        crossing_prob = torch.zeros_like(a_logit)
        if self.use_skeleton_head:
            output["skeleton"] = self.skeleton_head(torch.cat((av, prior), dim=1))
            skeleton_prob = torch.sigmoid(output["skeleton"])
        if self.use_crossing_head:
            output["crossing"] = self.crossing_head(
                torch.cat(
                    (av, prior, torch.sigmoid(a_logit), torch.sigmoid(v_logit), skeleton_prob), dim=1
                )
            )
            crossing_prob = torch.sigmoid(output["crossing"])
        if self.context_depth:
            aux = []
            for _ in range(self.context_depth):
                a_prob, v_prob = torch.sigmoid(a_logit), torch.sigmoid(v_logit)
                context = self.topology_fusion(
                    torch.cat((av, prior, a_prob, v_prob, skeleton_prob, crossing_prob), dim=1)
                )
                offset = self.context_head(torch.cat((context, a_prob, v_prob), dim=1))
                a_logit = a_logit + offset[:, 0:1]
                v_logit = v_logit + offset[:, 1:2]
                aux.append({"artery": a_logit, "vein": v_logit})
            output["artery"], output["vein"] = a_logit, v_logit
            output["aux_logits"] = aux
        if any(
            output[key].shape != (image.shape[0], 1, self.input_size, self.input_size)
            for key in ("artery", "vein", "optic_disc")
        ):
            raise RuntimeError("Output geometry mismatch")
        return output
