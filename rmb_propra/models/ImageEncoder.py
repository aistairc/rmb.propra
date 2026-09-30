"""ResNet image encoders shared by the policies and pretraining."""

import torch
import torch.nn as nn
from torchvision import models

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def normalize_rgb_tensor(images):
    mean = torch.as_tensor(IMAGENET_MEAN, dtype=images.dtype, device=images.device)
    std = torch.as_tensor(IMAGENET_STD, dtype=images.dtype, device=images.device)
    view_shape = [1] * (images.ndim - 3) + [3, 1, 1]
    return (images - mean.view(*view_shape)) / std.view(*view_shape)


def _make_norm_layer(norm_name, num_groups):
    if norm_name == "batch_norm":
        return nn.BatchNorm2d
    if norm_name == "group_norm":
        return lambda num_channels: nn.GroupNorm(num_groups, num_channels)
    raise ValueError(f"Unsupported norm type: {norm_name}")


class ResNetTokenizer(nn.Module):
    """torchvision ResNet (fc removed) that returns one token per image."""

    _builders = {
        18: (models.resnet18, models.ResNet18_Weights, 512),
        34: (models.resnet34, models.ResNet34_Weights, 512),
        50: (models.resnet50, models.ResNet50_Weights, 2048),
    }

    def __init__(
        self,
        size=18,
        norm_name="group_norm",
        num_groups=16,
        weights="IMAGENET1K_V1",
        restore_path="",
    ):
        super().__init__()

        if size not in self._builders:
            raise ValueError(f"Unsupported ResNet size: {size}")

        builder, weights_enum, embed_dim = self._builders[size]
        norm_layer = _make_norm_layer(norm_name, num_groups)
        self._model = builder(weights=None, norm_layer=norm_layer)
        self._model.fc = nn.Identity()
        self._embed_dim = embed_dim

        if weights:
            state_dict = weights_enum.verify(weights).get_state_dict(progress=True)
            if norm_name != "batch_norm":
                state_dict = {
                    key: value
                    for key, value in state_dict.items()
                    if "running_mean" not in key
                    and "running_var" not in key
                    and "num_batches_tracked" not in key
                }
            self._model.load_state_dict(state_dict, strict=False)

        if restore_path:
            restored = torch.load(restore_path, map_location="cpu", weights_only=False)
            state_dict = restored.get("features", restored.get("model", restored))
            self.load_state_dict(state_dict, strict=False)

    def forward(self, images):
        return self._model(images)[:, None]

    @property
    def embed_dim(self):
        return self._embed_dim


RESNET18_OUT_CHANNELS = 512


class ResNet18TokenBackbone(nn.Module):
    """ResNet-18 conv body + global average pooling + linear projection.

    ``body`` is an ``nn.Sequential`` whose indices follow torchvision's
    ResNet-18 children (0: conv1, 1: bn1, 4-7: layer1-4).
    """

    def __init__(self, hidden_dim):
        super().__init__()
        backbone = models.resnet18(weights=None)
        self.body = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
            backbone.layer4,
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Linear(RESNET18_OUT_CHANNELS, hidden_dim)

    def forward(self, x):
        return self.proj(self.pool(self.body(x)).flatten(1))
