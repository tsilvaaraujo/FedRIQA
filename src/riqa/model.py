"""MCF-Net: three DenseNet-121 branches over RGB/HSV/LAB, fused to 5 outputs.

Vendored from ``EyeQ/MCF_Net/networks/densenet_mcf.py``; the only change is
``_densenet121``, which bridges the legacy ``pretrained=`` and modern
``weights=`` torchvision APIs so the same code runs on either version.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


def _densenet121(pretrained: bool):
    """Build a torchvision DenseNet-121 across old and new torchvision APIs."""
    try:  # new API (torchvision >= 0.13)
        from torchvision.models import DenseNet121_Weights

        weights = DenseNet121_Weights.DEFAULT if pretrained else None
        return torchvision.models.densenet121(weights=weights)
    except (ImportError, AttributeError):  # legacy API
        return torchvision.models.densenet121(pretrained=pretrained)


class DenseNet121_v0(nn.Module):
    """Standard DenseNet-121 with a sigmoid classifier head over ``n_class``."""

    def __init__(self, n_class, pretrained=True):
        super().__init__()
        self.densenet121 = _densenet121(pretrained)
        num_ftrs = self.densenet121.classifier.in_features
        self.densenet121.classifier = nn.Sequential(
            nn.Linear(num_ftrs, n_class),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.densenet121(x)


class dense121_mcs(nn.Module):
    """Multi-channel / multi-colour-space DenseNet-121 (MCF-Net).

    Three DenseNet-121 branches (A/B/C) consume the RGB, HSV and LAB views of
    the same fundus image. The branches' class logits and their pooled feature
    maps are fused into a final quality decision. ``forward`` returns five
    heads: the three per-branch class outputs, the feature-fusion output, and
    the final fused decision (``combine3`` — the one used for inference).
    """

    def __init__(self, n_class, pretrained=True):
        super().__init__()

        self.densenet121 = _densenet121(pretrained)
        num_ftrs = self.densenet121.classifier.in_features

        A_model = DenseNet121_v0(n_class=n_class, pretrained=pretrained)
        self.featureA = A_model
        self.classA = A_model.densenet121.features

        B_model = DenseNet121_v0(n_class=n_class, pretrained=pretrained)
        self.featureB = B_model
        self.classB = B_model.densenet121.features

        C_model = DenseNet121_v0(n_class=n_class, pretrained=pretrained)
        self.featureC = C_model
        self.classC = C_model.densenet121.features

        self.combine1 = nn.Sequential(
            nn.Linear(n_class * 4, n_class),
            nn.Sigmoid(),
        )

        self.combine2 = nn.Sequential(
            nn.Linear(num_ftrs * 3, n_class),
            nn.Sigmoid(),
        )

    def _branch_features(self, x, y, z):
        """Per-branch class outputs and the fused ``3 * num_ftrs`` colour-space feature."""
        x1 = self.featureA(x)
        y1 = self.featureB(y)
        z1 = self.featureC(z)
        x2 = self.classA(x)
        x2 = F.relu(x2, inplace=True)
        x2 = F.adaptive_avg_pool2d(x2, (1, 1)).view(x2.size(0), -1)
        y2 = self.classB(y)
        y2 = F.relu(y2, inplace=True)
        y2 = F.adaptive_avg_pool2d(y2, (1, 1)).view(y2.size(0), -1)
        z2 = self.classC(z)
        z2 = F.relu(z2, inplace=True)
        z2 = F.adaptive_avg_pool2d(z2, (1, 1)).view(z2.size(0), -1)
        combine_feat = torch.cat((x2, y2, z2), 1)
        return x1, y1, z1, combine_feat

    def _general_heads(self, x1, y1, z1, combine_feat):
        combine = self.combine2(combine_feat)
        combine3 = torch.cat(
            (
                x1.view(x1.size(0), -1),
                y1.view(y1.size(0), -1),
                z1.view(z1.size(0), -1),
                combine.view(combine.size(0), -1),
            ),
            1,
        )
        combine3 = self.combine1(combine3)
        return combine, combine3

    def forward(self, x, y, z):
        x1, y1, z1, combine_feat = self._branch_features(x, y, z)
        combine, combine3 = self._general_heads(x1, y1, z1, combine_feat)
        return x1, y1, z1, combine, combine3


class dense121_mcs_attr(dense121_mcs):
    """MCF-Net plus one binary Sigmoid attribute head per attribute on the fused feature.

    ``forward`` returns the five MCF-Net heads (the general path, unchanged) plus a
    ``{attribute: (B, 1) probability}`` dict. Each head is a separate submodule, so
    it can be aggregated only over the clients that annotate that attribute.

    With ``inform_decision`` the fused quality decision also reads the attribute
    heads' probabilities: ``combine1`` takes the per-branch logits and the attribute
    vector, so the "why" feeds the "what". The attribute vector is detached, so the
    quality loss never trains the attribute heads; a general client still leaves them
    gradient-free and masked aggregation keeps excluding them.
    """

    def __init__(self, n_class, attributes, pretrained=True, inform_decision=False):
        super().__init__(n_class, pretrained=pretrained)
        num_ftrs = self.densenet121.classifier.in_features
        self.attribute_names = list(attributes)
        self.attr_heads = nn.ModuleDict(
            {
                name: nn.Sequential(nn.Linear(num_ftrs * 3, 1), nn.Sigmoid())
                for name in self.attribute_names
            }
        )
        self.inform_decision = bool(inform_decision)
        if self.inform_decision:
            self.combine1 = nn.Sequential(
                nn.Linear(n_class * 4 + len(self.attribute_names), n_class),
                nn.Sigmoid(),
            )

    def _decision_from_attr(self, x1, y1, z1, combine_feat, attr):
        """``combine3`` with ``combine1`` also reading the detached attribute vector."""
        combine = self.combine2(combine_feat)
        attr_vec = torch.cat([attr[name] for name in self.attribute_names], 1).detach()
        combine3 = torch.cat(
            (
                x1.view(x1.size(0), -1),
                y1.view(y1.size(0), -1),
                z1.view(z1.size(0), -1),
                combine.view(combine.size(0), -1),
                attr_vec,
            ),
            1,
        )
        return combine, self.combine1(combine3)

    def forward(self, x, y, z):
        x1, y1, z1, combine_feat = self._branch_features(x, y, z)
        attr = {name: head(combine_feat) for name, head in self.attr_heads.items()}
        if self.inform_decision:
            combine, combine3 = self._decision_from_attr(x1, y1, z1, combine_feat, attr)
        else:
            combine, combine3 = self._general_heads(x1, y1, z1, combine_feat)
        return x1, y1, z1, combine, combine3, attr
