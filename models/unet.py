import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    # 0 = background, 1..6 = nuclei classes
    def __init__(self, n_classes: int = 7, small: bool = False):
        """
        Args:
            n_classes: number of output segmentation classes (default 7).
            small: if True, use fewer channels (16/32/64 instead of 64/128/256).
                   Useful for CPU or memory-constrained training.
        """
        super().__init__()
        base = 64 if not small else 16  # shrink channels for small mode

        self.enc1 = DoubleConv(3, base)
        self.enc2 = DoubleConv(base, base * 2)
        self.enc3 = DoubleConv(base * 2, base * 4)
        self.pool = nn.MaxPool2d(2)

        self.up1 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec1 = DoubleConv(base * 2 + base * 2, base * 2)

        self.up2 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec2 = DoubleConv(base + base, base)

        self.out_conv = nn.Conv2d(base, n_classes, 1)

    def forward(self, x):
        x1 = self.enc1(x)  # [B, base, 256, 256]
        x2 = self.enc2(self.pool(x1))  # [B, base*2, 128, 128]
        x3 = self.enc3(self.pool(x2))  # [B, base*4, 64, 64]

        u1 = self.up1(x3)  # [B, base*2, 128, 128]
        u1 = torch.cat([u1, x2], dim=1)
        u1 = self.dec1(u1)

        u2 = self.up2(u1)  # [B, base, 256, 256]
        u2 = torch.cat([u2, x1], dim=1)
        u2 = self.dec2(u2)

        return self.out_conv(u2)  # [B, n_classes, 256, 256]
