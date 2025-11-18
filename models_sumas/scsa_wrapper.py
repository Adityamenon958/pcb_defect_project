# models_sumas/scsa_wrapper.py
"""
SCSA wrapper: prefer official SCSA if available, otherwise use fallback.
"""

try:
    # If you cloned an SCSA repo adjust import path here.
    from SCSA.models.scsa import SCSA  # <-- change if your clone path differs
except Exception:
    import torch
    import torch.nn as nn

    class SCSA(nn.Module):
        """Fallback simple SCSA-like block (channel + spatial fusion)."""
        def __init__(self, channels, reduction=8):
            super().__init__()
            mid = max(1, channels // reduction)
            self.ca = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(channels, mid, 1, bias=True),
                nn.ReLU(inplace=True),
                nn.Conv2d(mid, channels, 1, bias=True),
                nn.Sigmoid()
            )
            self.spa = nn.Sequential(
                nn.Conv2d(channels, max(1, channels // 2), 3, padding=1, bias=True),
                nn.ReLU(inplace=True),
                nn.Conv2d(max(1, channels // 2), 1, 7, padding=3, bias=True),
                nn.Sigmoid()
            )
            self.proj = nn.Conv2d(channels, channels, 1, bias=True)

        def forward(self, x):
            ca = self.ca(x) * x
            sa = x * self.spa(x)
            return self.proj(x + ca + sa)
