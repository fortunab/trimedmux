"""Small, fully specified CNNs with disjoint, domain-specific label spaces."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F

DOMAINS = ("histology", "cytology", "mri")
CLASSES = (8, 5, 4)
OFFSETS = (0, 8, 13)


def conv_norm(cin, cout, kernel=3, stride=1, groups=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel, stride, kernel // 2 if kernel % 2 else 0,
                  groups=groups, bias=False),
        nn.GroupNorm(4, cout), nn.GELU())


class SplitMixer(nn.Module):
    """Half-channel 3x3/5x5 depthwise mixing, grouped pointwise mixing, shuffle."""
    def __init__(self, channels):
        super().__init__()
        half = channels // 2
        self.spatial3 = nn.Conv2d(half, half, 3, padding=1, groups=half, bias=False)
        self.spatial5 = nn.Conv2d(half, half, 5, padding=2, groups=half, bias=False)
        self.norm = nn.GroupNorm(4, channels)
        self.pointwise = nn.Conv2d(channels, channels, 1, groups=4, bias=False)
        self.norm2 = nn.GroupNorm(4, channels)

    def forward(self, x):
        a, b = x.chunk(2, dim=1)
        h = F.gelu(self.norm(torch.cat((self.spatial3(a), self.spatial5(b)), dim=1)))
        h = self.norm2(self.pointwise(h))
        n, c, height, width = h.shape
        h = h.reshape(n, 4, c // 4, height, width).transpose(1, 2).reshape_as(h)
        return F.gelu(x + h)


class StudentEncoder(nn.Module):
    feature_dim = 64

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            conv_norm(3, 16, 4, 4), SplitMixer(16), SplitMixer(16),
            conv_norm(16, 32, 3, 2), SplitMixer(32), SplitMixer(32),
            conv_norm(32, 64, 3, 2), SplitMixer(64), SplitMixer(64),
            nn.AdaptiveAvgPool2d(1), nn.Flatten())

    def forward(self, x):
        return self.layers(x)


class Residual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(conv_norm(channels, channels),
                                    nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                                    nn.GroupNorm(4, channels))

    def forward(self, x):
        return F.gelu(x + self.layers(x))


class TeacherEncoder(nn.Module):
    feature_dim = 128

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            conv_norm(3, 32, 4, 4), Residual(32),
            conv_norm(32, 64, 3, 2), Residual(64),
            conv_norm(64, 128, 3, 2), Residual(128),
            nn.AdaptiveAvgPool2d(1), nn.Flatten())

    def forward(self, x):
        return self.layers(x)


class Classifier(nn.Module):
    def __init__(self, classes, teacher=False):
        super().__init__()
        self.encoder = TeacherEncoder() if teacher else StudentEncoder()
        self.head = nn.Linear(self.encoder.feature_dim, classes)

    def forward(self, x, return_features=False):
        h = self.encoder(x)
        z = self.head(h)
        return (z, h) if return_features else z


class Router(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            conv_norm(3, 8, 4, 4), conv_norm(8, 8, 3, 2, groups=8),
            conv_norm(8, 16, 1), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, 3))

    def forward(self, x):
        return self.layers(x)


class SharedClassifier(nn.Module):
    """Same student encoder, three heads; the domain is known at inference."""
    def __init__(self):
        super().__init__()
        self.encoder = StudentEncoder()
        self.heads = nn.ModuleList(nn.Linear(64, c) for c in CLASSES)

    def forward(self, x, domain):
        return self.heads[domain](self.encoder(x))


class RoutedBank(nn.Module):
    def __init__(self, router, experts):
        super().__init__()
        self.router = router
        self.experts = nn.ModuleList(experts)

    def forward(self, x):
        """True sparse dispatch: execute only the selected expert for each image."""
        domain = self.router(x).argmax(1)
        label = torch.empty_like(domain)
        for d, expert in enumerate(self.experts):
            selected = torch.where(domain == d)[0]
            if selected.numel():
                label[selected] = expert(x[selected]).argmax(1)
        return domain, label

    def joint_log_probs(self, x):
        """Differentiable, normalized distribution over the disjoint union of labels.

        All experts run here, for attack construction and dense comparisons only.
        This is not the hard-dispatch deployment path.
        """
        log_r = self.router(x).log_softmax(1)
        return torch.cat([log_r[:, d:d+1] + expert(x).log_softmax(1)
                          for d, expert in enumerate(self.experts)], dim=1)


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())
