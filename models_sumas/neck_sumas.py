# models_sumas/neck_sumas.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from .scsa_wrapper import SCSA

class ConvBNAct(nn.Module):
    def __init__(self, in_ch, out_ch, k=1, p=0, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=k, padding=p, stride=stride, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class UpSampleCat(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = ConvBNAct(in_ch, out_ch, k=1, p=0)
    def forward(self, x_high, x_low):
        up = F.interpolate(x_high, size=x_low.shape[-2:], mode='nearest')
        cat = torch.cat([up, x_low], dim=1)
        return self.conv(cat)

class DownMerge(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        # Use stride=1 because we will match spatial sizes via interpolation
        self.conv = ConvBNAct(in_ch, out_ch, k=3, p=1, stride=1)
    def forward(self, x_low, x_high):
        # Robust: interpolate x_low to exactly match x_high spatial size, then concat
        down = F.interpolate(x_low, size=x_high.shape[-2:], mode='nearest')
        cat = torch.cat([down, x_high], dim=1)
        return self.conv(cat)

class ASFSDINeck(nn.Module):
    """
    Conservative ASF-SDI-like neck.
    in_channels: tuple/list of 3 ints for incoming feature channels [C3 (high-res), C4, C5 (low-res)]
    out_channels: desired unified channel count (common = 256)
    """
    def __init__(self, in_channels=(256,512,1024), out_channels=256, use_attention=True):
        super().__init__()
        c3, c4, c5 = in_channels
        self.out_ch = out_channels
        # project incoming feature maps to common out_channels
        self.p3 = ConvBNAct(c3, out_channels, k=1)
        self.p4 = ConvBNAct(c4, out_channels, k=1)
        self.p5 = ConvBNAct(c5, out_channels, k=1)
        # top-down fusion
        self.up_p5_p4 = UpSampleCat(out_channels + out_channels, out_channels)
        self.up_p4_p3 = UpSampleCat(out_channels + out_channels, out_channels)
        # bottom-up fusion
        self.down_p3_p4 = DownMerge(out_channels + out_channels, out_channels)
        self.down_p4_p5 = DownMerge(out_channels + out_channels, out_channels)
        # attention
        self.use_attention = use_attention
        if use_attention:
            self.att3 = SCSA(out_channels)
            self.att4 = SCSA(out_channels)
            self.att5 = SCSA(out_channels)
        # final refine convs
        self.out3 = ConvBNAct(out_channels, out_channels, k=3, p=1)
        self.out4 = ConvBNAct(out_channels, out_channels, k=3, p=1)
        self.out5 = ConvBNAct(out_channels, out_channels, k=3, p=1)

    def forward(self, feats):
        # feats expected: [feat_c3 (high-res), feat_c4, feat_c5 (low-res)]
        assert len(feats) == 3, "Expect 3 feature maps [C3,C4,C5]"
        c3, c4, c5 = feats
        p3 = self.p3(c3)
        p4 = self.p4(c4)
        p5 = self.p5(c5)

        td_p4 = self.up_p5_p4(p5, p4)  # fuse p5 -> p4
        td_p3 = self.up_p4_p3(td_p4, p3)  # fuse p4 -> p3

        bu_p4 = self.down_p3_p4(td_p3, td_p4)  # refine p4
        bu_p5 = self.down_p4_p5(bu_p4, p5)     # refine p5

        out3 = td_p3 + p3
        out4 = td_p4 + bu_p4 + p4
        out5 = p5 + bu_p5

        if self.use_attention:
            out3 = self.att3(out3)
            out4 = self.att4(out4)
            out5 = self.att5(out5)

        out3 = self.out3(out3)
        out4 = self.out4(out4)
        out5 = self.out5(out5)
        return [out3, out4, out5]
