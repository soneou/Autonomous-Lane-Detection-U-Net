"""
Enhanced U-Net with Attention Gates for Lane Detection.

Improvements over baseline:
  - Attention gates on skip connections → focus on lane pixels
  - Dropout regularization → reduce overfitting
  - Deeper bottleneck with dilated convolutions → larger receptive field
  - Configurable number of output classes (binary by default)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ──────────────────────────────────────────────
# Building Blocks
# ──────────────────────────────────────────────

class DoubleConv(nn.Module):
    """Two Conv→BN→ReLU layers with optional dropout."""

    def __init__(self, in_c: int, out_c: int, dropout: float = 0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(p=dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AttentionGate(nn.Module):
    """
    Attention gate (Oktay et al., 2018).
    Suppresses irrelevant skip-connection features so the decoder
    focuses on lane-shaped regions.
    """

    def __init__(self, F_g: int, F_l: int, F_int: int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, 1, bias=True),
            nn.BatchNorm2d(F_int),
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, 1, bias=True),
            nn.BatchNorm2d(F_int),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, 1, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        # Align spatial size
        if g1.shape != x1.shape:
            g1 = F.interpolate(g1, size=x1.shape[2:], mode="bilinear", align_corners=False)
        psi = F.relu(g1 + x1, inplace=True)
        psi = self.psi(psi)
        return x * psi


class DilatedBottleneck(nn.Module):
    """Bottleneck with dilated convolutions for a larger receptive field."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1,  dilation=1,  bias=False),
            nn.BatchNorm2d(channels), nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=2,  dilation=2,  bias=False),
            nn.BatchNorm2d(channels), nn.ReLU(inplace=True),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=4,  dilation=4,  bias=False),
            nn.BatchNorm2d(channels), nn.ReLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(channels * 3, channels, 1, bias=False),
            nn.BatchNorm2d(channels), nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fuse(torch.cat([self.conv1(x), self.conv2(x), self.conv3(x)], dim=1))


# ──────────────────────────────────────────────
# Attention U-Net
# ──────────────────────────────────────────────

class AttentionUNet(nn.Module):
    """
    U-Net with Attention Gates.

    Args:
        in_channels  : input image channels (3 for RGB)
        out_channels : output mask channels (1 for binary lane mask)
        base_filters : feature map count at first encoder stage (default 64)
        dropout      : dropout rate in bottleneck (default 0.3)
    """

    def __init__(
        self,
        in_channels:  int = 3,
        out_channels: int = 1,
        base_filters: int = 64,
        dropout:      float = 0.3,
    ):
        super().__init__()
        f = base_filters

        # Encoder
        self.enc1 = DoubleConv(in_channels, f)
        self.enc2 = DoubleConv(f,     f * 2)
        self.enc3 = DoubleConv(f * 2, f * 4)
        self.enc4 = DoubleConv(f * 4, f * 8)
        self.pool = nn.MaxPool2d(2)

        # Bottleneck
        self.bottleneck   = DoubleConv(f * 8, f * 16, dropout=dropout)
        self.dil_bottleneck = DilatedBottleneck(f * 16)

        # Decoder + Attention
        # up4 output has f*8 channels → that's g; skip e4 has f*8 channels → that's x
        self.up4   = nn.ConvTranspose2d(f * 16, f * 8, 2, 2)
        self.att4  = AttentionGate(F_g=f * 8,  F_l=f * 8,  F_int=f * 4)
        self.dec4  = DoubleConv(f * 16, f * 8)

        self.up3   = nn.ConvTranspose2d(f * 8, f * 4, 2, 2)
        self.att3  = AttentionGate(F_g=f * 4,  F_l=f * 4,  F_int=f * 2)
        self.dec3  = DoubleConv(f * 8, f * 4)

        self.up2   = nn.ConvTranspose2d(f * 4, f * 2, 2, 2)
        self.att2  = AttentionGate(F_g=f * 2,  F_l=f * 2,  F_int=f)
        self.dec2  = DoubleConv(f * 4, f * 2)

        self.up1   = nn.ConvTranspose2d(f * 2, f, 2, 2)
        self.att1  = AttentionGate(F_g=f,      F_l=f,       F_int=f // 2)
        self.dec1  = DoubleConv(f * 2, f)

        self.final = nn.Conv2d(f, out_channels, 1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        # Bottleneck
        b = self.bottleneck(self.pool(e4))
        b = self.dil_bottleneck(b)

        # Decoder with attention gates
        d4 = self.up4(b)
        e4 = self.att4(d4, e4)
        d4 = self.dec4(torch.cat([d4, e4], dim=1))

        d3 = self.up3(d4)
        e3 = self.att3(d3, e3)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = self.up2(d3)
        e2 = self.att2(d2, e2)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(d2)
        e1 = self.att1(d1, e1)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return self.final(d1)


# Keep original name for backward compatibility
class UNet(AttentionUNet):
    """Alias so existing imports still work."""
    pass


# ──────────────────────────────────────────────
# Quick smoke test
# ──────────────────────────────────────────────
if __name__ == "__main__":
    model = AttentionUNet()
    x = torch.randn(2, 3, 256, 512)
    y = model(x)
    print(f"Input:  {x.shape}")
    print(f"Output: {y.shape}")   # (2, 1, 256, 512)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params: {params:,}")
