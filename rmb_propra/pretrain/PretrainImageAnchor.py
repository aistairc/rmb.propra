"""
Image-anchored contrastive pretraining of the fingertip sensor encoders
(baseline of PROPRA; see ``PretrainPropra``).
Each sensor history is aligned with the camera image of the same time step.
The pretraining objective is a generic image-sensor contrastive loss; either
symmetric InfoNCE (originally popularized by CLIP for image-language) or a
pairwise sigmoid loss (popularized by SigLIP). The legacy names "clip"/"siglip"
are retained as deprecated aliases of "infonce"/"sigmoid_pairwise".
Reference: https://sites.google.com/andrew.cmu.edu/visuo-tactile-pretraining
"""

import argparse
import datetime
import os
import pickle
import random
import sys
from collections import OrderedDict
from collections.abc import Mapping
from pathlib import Path

import cv2
import numpy as np
import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from robo_manip_baselines.common import (
    DataKey,
    DatasetBase,
    RmbData,
    find_rmb_files,
    get_skipped_data_seq,
    set_random_seed,
)
from robo_manip_baselines.common.utils.DataUtils import normalize_data

from ..models.ImageEncoder import ResNetTokenizer, normalize_rgb_tensor
from ..policy.fingertip_sensor_policy.SensorComponents import (
    build_episode_key_sets,
    SensorMLPEncoder,
    SensorTransformerEncoder,
    get_sensor_chunk_key,
    load_sensor_history_from_rmb_data,
)


# Note: PretrainImageAnchorDataset is used for per-step contrastive learning.
class PretrainImageAnchorDataset(DatasetBase):
    def setup_variables(self):
        skip = self.model_meta_info["data"]["skip"]
        self.episode_keys = build_episode_key_sets(self.filenames)
        self.episode_lengths = []
        for filename in self.filenames:
            with RmbData(filename, self.enable_rmb_cache) as rmb_data:
                self.episode_lengths.append(
                    int(rmb_data[DataKey.TIME][::skip].shape[0])
                )

        self.cumulative_lengths = np.cumsum(self.episode_lengths, dtype=np.int64)

    def __len__(self):
        if len(self.cumulative_lengths) == 0:
            return 0
        return int(self.cumulative_lengths[-1])

    def _resolve_global_index(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)

        episode_idx = int(
            np.searchsorted(self.cumulative_lengths, index, side="right")
        )
        prev_total = (
            0 if episode_idx == 0 else int(self.cumulative_lengths[episode_idx - 1])
        )
        time_idx = int(index - prev_total)
        return episode_idx, time_idx

    def __getitem__(self, index):
        skip = self.model_meta_info["data"]["skip"]
        chunk_size = self.model_meta_info["data"]["chunk_size"]
        image_size = tuple(self.model_meta_info["data"]["image_size"])
        camera_names = self.model_meta_info["image"]["camera_names"]
        sensor_meta = self.model_meta_info["sensor"]
        sensor_keys = sensor_meta["keys"]
        episode_idx, time_idx = self._resolve_global_index(index)

        # Resize during decoding so that the RmbData cache holds image_size frames
        # instead of full-resolution ones (ignored for the single-HDF5 format,
        # which is why the resize fallback below is kept).
        with RmbData(
            self.filenames[episode_idx], self.enable_rmb_cache, image_size=image_size
        ) as rmb_data:
            sensor_history_dict = OrderedDict(
                (
                    key,
                    load_sensor_history_from_rmb_data(
                        rmb_data,
                        key,
                        time_idx,
                        skip,
                        chunk_size,
                        available_keys=self.episode_keys[episode_idx],
                    ),
                )
                for key in sensor_keys
            )
            images = np.stack(
                [
                    # Decode only the single frame we need (== [::skip][time_idx])
                    # instead of decoding and caching the whole episode video.
                    rmb_data[DataKey.get_rgb_image_key(camera_name)][time_idx * skip]
                    for camera_name in camera_names
                ],
                axis=0,
            )

        if images.shape[-3:-1] != image_size[::-1]:
            flat_images = images.reshape(-1, *images.shape[-3:])
            flat_images = np.array(
                [cv2.resize(image, image_size) for image in flat_images]
            )
            images = flat_images.reshape(
                images.shape[0], image_size[1], image_size[0], 3
            )

        sensor_history_dict = OrderedDict(
            (
                key,
                normalize_data(sensor_history_dict[key], sensor_meta["per_key"][key]),
            )
            for key in sensor_keys
        )
        _, _, images = self.pre_convert_data(None, None, images)
        sensor_tensor_dict = {
            key: torch.tensor(value, dtype=torch.float32)
            for key, value in sensor_history_dict.items()
        }
        images_tensor = torch.tensor(images, dtype=torch.uint8)
        _, _, images_tensor = self.augment_data(None, None, images_tensor)
        if sensor_meta["aug_std"] > 0.0:
            sensor_tensor_dict = {
                key: value + sensor_meta["aug_std"] * torch.randn_like(value)
                for key, value in sensor_tensor_dict.items()
            }
        images_tensor = normalize_rgb_tensor(images_tensor)

        return {
            "sensor": sensor_tensor_dict,
            "images": images_tensor,
        }


class ClipProjectionHead(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        return F.normalize(self.linear(x), dim=-1)


# Note: Do linear transformations to clip_dim
# Reference : <https://github.com/Abraham190137/TactileACT/blob/main/clip_pretraining.py>
# features: ResNetTokenizer
# vision_projection: Projection Head
# sensor_encoder: SensorMLPEncoder or SensorTransformerEncoder
class ImageAnchorPretrainModel(nn.Module):
    def __init__(
        self,
        *,
        camera_names,
        sensor_dims,
        sensor_chunk_size,
        clip_dim,
        sensor_encoder_type,
        sensor_mlp_hidden_dim,
        sensor_transformer_dim,
        sensor_transformer_num_heads,
        sensor_transformer_num_layers,
        sensor_transformer_dropout,
        sensor_transformer_dim_feedforward,
        feature_backbone,
        feature_norm,
        feature_num_groups,
        feature_weights,
        feature_restore_path,
        freeze_vision,
        init_logit_scale,
        init_logit_bias,
    ):
        super().__init__()

        self.camera_names = list(camera_names)
        self.sensor_keys = list(sensor_dims.keys())
        self.vision_features = nn.ModuleDict(
            {
                camera_name: ResNetTokenizer(
                    size=feature_backbone,
                    norm_name=feature_norm,
                    num_groups=feature_num_groups,
                    weights=feature_weights,
                    restore_path="",
                )
                for camera_name in self.camera_names
            }
        )
        self.freeze_vision = freeze_vision
        self.vision_projections = nn.ModuleDict(
            {
                camera_name: ClipProjectionHead(
                    self.vision_features[camera_name].embed_dim, clip_dim
                )
                for camera_name in self.camera_names
            }
        )
        self.sensor_encoder_type = sensor_encoder_type
        self.sensor_encoders = nn.ModuleDict(
            {
                sensor_key: self._build_sensor_encoder(
                    sensor_dim=sensor_dim,
                    sensor_chunk_size=sensor_chunk_size,
                    clip_dim=clip_dim,
                    sensor_encoder_type=sensor_encoder_type,
                    sensor_mlp_hidden_dim=sensor_mlp_hidden_dim,
                    sensor_transformer_dim=sensor_transformer_dim,
                    sensor_transformer_num_heads=sensor_transformer_num_heads,
                    sensor_transformer_num_layers=sensor_transformer_num_layers,
                    sensor_transformer_dropout=sensor_transformer_dropout,
                    sensor_transformer_dim_feedforward=sensor_transformer_dim_feedforward,
                )
                for sensor_key, sensor_dim in sensor_dims.items()
            }
        )
        self.logit_scale = nn.Parameter(
            torch.tensor(init_logit_scale, dtype=torch.float32)
        )
        self.logit_bias = nn.Parameter(
            torch.tensor(init_logit_bias, dtype=torch.float32)
        )
        if feature_restore_path:
            self._load_vision_restore_path(feature_restore_path)
            self._load_sensor_restore_path(feature_restore_path)
        if self.freeze_vision:
            self._freeze_vision_backbone()

    def _build_sensor_encoder(
        self,
        *,
        sensor_dim,
        sensor_chunk_size,
        clip_dim,
        sensor_encoder_type,
        sensor_mlp_hidden_dim,
        sensor_transformer_dim,
        sensor_transformer_num_heads,
        sensor_transformer_num_layers,
        sensor_transformer_dropout,
        sensor_transformer_dim_feedforward,
    ):
        if sensor_encoder_type == "mlp":
            return SensorMLPEncoder(
                sensor_chunk_size * sensor_dim,
                sensor_mlp_hidden_dim,
                clip_dim,
            )
        if sensor_encoder_type == "transformer":
            return SensorTransformerEncoder(
                sensor_dim,
                sensor_transformer_dim,
                sensor_transformer_num_heads,
                sensor_transformer_num_layers,
                clip_dim,
                dim_feedforward=sensor_transformer_dim_feedforward,
                dropout=sensor_transformer_dropout,
                max_seq_len=sensor_chunk_size,
            )
        raise ValueError(f"Unsupported sensor encoder type: {sensor_encoder_type}")

    def _load_vision_restore_path(self, restore_path):
        restored = torch.load(restore_path, map_location="cpu", weights_only=False)
        exported_camera_names = restored.get("export_camera_names")
        features_state = restored.get("features")
        if isinstance(features_state, dict) and all(
            isinstance(value, dict) for value in features_state.values()
        ):
            if exported_camera_names is None:
                exported_camera_names = list(features_state.keys())
            for camera_name in self.camera_names:
                if camera_name not in features_state:
                    raise ValueError(
                        f"Camera '{camera_name}' not found in feature_restore_path={restore_path}."
                    )
                self.vision_features[camera_name].load_state_dict(
                    features_state[camera_name], strict=False
                )
        else:
            state_dict = features_state if features_state is not None else restored.get(
                "model", restored
            )
            for camera_name in self.camera_names:
                self.vision_features[camera_name].load_state_dict(
                    state_dict, strict=False
                )

    def _load_sensor_restore_path(self, restore_path):
        restored = torch.load(restore_path, map_location="cpu", weights_only=False)
        if "sensor_encoders" in restored:
            sensor_encoder_state = restored["sensor_encoders"]
            missing_keys = [
                sensor_key
                for sensor_key in self.sensor_keys
                if sensor_key not in sensor_encoder_state
            ]
            if missing_keys:
                raise ValueError(
                    "sensor_encoders are missing from feature_restore_path for "
                    f"{missing_keys}."
                )
            for sensor_key in self.sensor_keys:
                self.sensor_encoders[sensor_key].load_state_dict(
                    sensor_encoder_state[sensor_key]
                )
            return

        if "sensor_encoder" in restored:
            if len(self.sensor_keys) != 1:
                raise ValueError(
                    "Legacy feature_restore_path only contains a single sensor_encoder, "
                    f"but this run expects {len(self.sensor_keys)} sensor keys."
                )
            self.sensor_encoders[self.sensor_keys[0]].load_state_dict(
                restored["sensor_encoder"]
            )

    def _freeze_vision_backbone(self):
        for vision_feature in self.vision_features.values():
            for param in vision_feature.parameters():
                param.requires_grad = False
            vision_feature.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_vision:
            # Keep normalization/statistics in inference mode when the
            # image backbone is frozen.
            for vision_feature in self.vision_features.values():
                vision_feature.eval()
        return self

    def encode_images(self, images):
        batch_size, n_cameras = images.shape[:2]
        if n_cameras != len(self.camera_names):
            raise ValueError(
                f"Expected {len(self.camera_names)} cameras, but got {n_cameras}."
            )

        image_embeddings = []
        for camera_idx, camera_name in enumerate(self.camera_names):
            image_features = self.vision_features[camera_name](
                images[:, camera_idx]
            ).squeeze(1)
            image_embeddings.append(
                self.vision_projections[camera_name](image_features).unsqueeze(1)
            )
        return torch.cat(image_embeddings, dim=1)

    def encode_sensor(self, sensor):
        if not isinstance(sensor, Mapping):
            if len(self.sensor_keys) != 1:
                raise ValueError(
                    "sensor must be a mapping when multiple sensor encoders are configured."
                )
            sensor = {self.sensor_keys[0]: sensor}

        missing_keys = [key for key in self.sensor_keys if key not in sensor]
        if missing_keys:
            raise ValueError(f"sensor is missing keys: {missing_keys}")

        return {
            sensor_key: self.sensor_encoders[sensor_key](sensor[sensor_key])
            for sensor_key in self.sensor_keys
        }

    def export_feature_checkpoint(self):
        export_bundle = {
            "features": {
                camera_name: self.vision_features[camera_name].state_dict()
                for camera_name in self.camera_names
            },
            "vision_projection": {
                camera_name: self.vision_projections[camera_name].state_dict()
                for camera_name in self.camera_names
            },
            "sensor_encoders": {
                sensor_key: self.sensor_encoders[sensor_key].state_dict()
                for sensor_key in self.sensor_keys
            },
            "logit_scale": float(self.logit_scale.detach().exp().cpu().item()),
            "logit_bias": float(self.logit_bias.detach().cpu().item()),
        }
        if len(self.sensor_keys) == 1:
            export_bundle["sensor_encoder"] = export_bundle["sensor_encoders"][
                self.sensor_keys[0]
            ]
        return export_bundle



# -- Loss Functions -- #

# Mapping from user-facing contrastive_loss_type values to the canonical names.
# The legacy "clip"/"siglip" names are kept as deprecated aliases.
CONTRASTIVE_LOSS_ALIASES = {
    "infonce": "infonce",
    "sigmoid_pairwise": "sigmoid_pairwise",
    "clip": "infonce",
    "siglip": "sigmoid_pairwise",
}


# Symmetric InfoNCE loss between image and sensor embeddings.
# Reference: <https://github.com/openai/CLIP/tree/main>
# Reference: <https://github.com/Abraham190137/TactileACT/blob/5a533f76f15c54dbb66e19fbe30b7318b2281211/clip_pretraining.py#L359>
def compute_infonce_loss(image_embeddings, sensor_embeddings, logit_scale):
    batch_size, n_cameras, _ = image_embeddings.shape
    labels = torch.arange(batch_size, device=image_embeddings.device)
    scale = torch.clamp(logit_scale.exp(), max=100.0)

    per_camera_losses = []
    for camera_idx in range(n_cameras):
        # Note: We train the backbones for each camera image
        logits = scale * image_embeddings[:, camera_idx] @ sensor_embeddings.T
        image_loss = F.cross_entropy(logits, labels)
        sensor_loss = F.cross_entropy(logits.T, labels)
        per_camera_losses.append(0.5 * (image_loss + sensor_loss))

    per_camera_losses = torch.stack(per_camera_losses)
    return per_camera_losses.mean(), per_camera_losses


# Pairwise sigmoid contrastive loss.
def compute_sigmoid_pairwise_loss(image_embeddings, sensor_embeddings, logit_scale, logit_bias):
    batch_size, n_cameras, _ = image_embeddings.shape
    scale = torch.clamp(logit_scale.exp(), max=100.0)
    labels = 2.0 * torch.eye(
        batch_size,
        dtype=image_embeddings.dtype,
        device=image_embeddings.device,
    ) - 1.0

    per_camera_losses = []
    for camera_idx in range(n_cameras):
        logits = scale * image_embeddings[:, camera_idx] @ sensor_embeddings.T
        logits = logits + logit_bias
        loss = -F.logsigmoid(labels * logits).sum(dim=-1).mean()
        per_camera_losses.append(loss)

    per_camera_losses = torch.stack(per_camera_losses)
    return per_camera_losses.mean(), per_camera_losses


def compute_feature_regression_loss(image_embeddings, sensor_embeddings):
    teacher_embeddings = image_embeddings.detach()
    regression_loss = (sensor_embeddings[:, None, :] - teacher_embeddings).square()
    per_camera_losses = regression_loss.mean(dim=(0, 2))
    return per_camera_losses.mean(), per_camera_losses


def compute_multi_sensor_infonce_loss(image_embeddings, sensor_embeddings_by_key, logit_scale):
    per_key_losses = []
    for sensor_embeddings in sensor_embeddings_by_key.values():
        loss, _ = compute_infonce_loss(image_embeddings, sensor_embeddings, logit_scale)
        per_key_losses.append(loss)
    return torch.stack(per_key_losses).mean()


def compute_multi_sensor_sigmoid_pairwise_loss(
    image_embeddings,
    sensor_embeddings_by_key,
    logit_scale,
    logit_bias,
):
    per_key_losses = []
    for sensor_embeddings in sensor_embeddings_by_key.values():
        loss, _ = compute_sigmoid_pairwise_loss(
            image_embeddings,
            sensor_embeddings,
            logit_scale,
            logit_bias,
        )
        per_key_losses.append(loss)
    return torch.stack(per_key_losses).mean()


# -- Sensor-to-sensor contrastive losses (multi-sensor only) -- #
#
# These objectives align embeddings of different sensor modalities (e.g. tactile
# and proximity) at the same time step, in addition to the existing
# vision <-> sensor alignment. They are only meaningful when at least two
# sensor keys are present, and are exposed via an opt-in weight argument so
# existing single-sensor / vision-only setups behave identically.
def _pair_infonce_loss(emb_a, emb_b, logit_scale):
    batch_size = emb_a.shape[0]
    labels = torch.arange(batch_size, device=emb_a.device)
    scale = torch.clamp(logit_scale.exp(), max=100.0)
    logits = scale * emb_a @ emb_b.T
    loss_a = F.cross_entropy(logits, labels)
    loss_b = F.cross_entropy(logits.T, labels)
    return 0.5 * (loss_a + loss_b)


def _pair_sigmoid_pairwise_loss(emb_a, emb_b, logit_scale, logit_bias):
    batch_size = emb_a.shape[0]
    scale = torch.clamp(logit_scale.exp(), max=100.0)
    labels = (
        2.0
        * torch.eye(batch_size, dtype=emb_a.dtype, device=emb_a.device)
        - 1.0
    )
    logits = scale * emb_a @ emb_b.T + logit_bias
    return -F.logsigmoid(labels * logits).sum(dim=-1).mean()


def compute_sensor_pair_infonce_loss(sensor_embeddings_by_key, logit_scale):
    keys = list(sensor_embeddings_by_key.keys())
    if len(keys) < 2:
        return None
    pair_losses = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            pair_losses.append(
                _pair_infonce_loss(
                    sensor_embeddings_by_key[keys[i]],
                    sensor_embeddings_by_key[keys[j]],
                    logit_scale,
                )
            )
    return torch.stack(pair_losses).mean()


def compute_sensor_pair_sigmoid_pairwise_loss(
    sensor_embeddings_by_key,
    logit_scale,
    logit_bias,
):
    keys = list(sensor_embeddings_by_key.keys())
    if len(keys) < 2:
        return None
    pair_losses = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            pair_losses.append(
                _pair_sigmoid_pairwise_loss(
                    sensor_embeddings_by_key[keys[i]],
                    sensor_embeddings_by_key[keys[j]],
                    logit_scale,
                    logit_bias,
                )
            )
    return torch.stack(pair_losses).mean()


# Deprecated aliases retained for backward compatibility with external callers.
compute_clip_loss = compute_infonce_loss
compute_siglip_loss = compute_sigmoid_pairwise_loss
compute_multi_sensor_clip_loss = compute_multi_sensor_infonce_loss
compute_multi_sensor_siglip_loss = compute_multi_sensor_sigmoid_pairwise_loss


def compute_multi_sensor_feature_regression_loss(
    image_embeddings,
    sensor_embeddings_by_key,
):
    per_key_losses = []
    for sensor_embeddings in sensor_embeddings_by_key.values():
        loss, _ = compute_feature_regression_loss(image_embeddings, sensor_embeddings)
        per_key_losses.append(loss)
    return torch.stack(per_key_losses).mean()

# -- Pretraining entry point -- #

class PretrainImageAnchor:
    DatasetClass = PretrainImageAnchorDataset

    def __init__(self):
        self.setup_args()
        set_random_seed(self.args.seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.setup_rmb_files()
        self.setup_model_meta_info()
        self.setup_dataset()
        self.setup_model()
        self.load_resume_checkpoint()

    def setup_args(self):
        parser = argparse.ArgumentParser(
            formatter_class=argparse.ArgumentDefaultsHelpFormatter
        )
        parser.add_argument("--dataset_dir", type=str, required=True, help="dataset directory")
        parser.add_argument(
            "--checkpoint_dir",
            type=str,
            default=None,
            help="directory used to save pretraining checkpoints",
        )
        parser.add_argument(
            "--resume_checkpoint",
            type=str,
            default=None,
            help="resume full pretraining state from this checkpoint",
        )
        parser.add_argument(
            "--enable_rmb_cache",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="enable RmbData caching",
        )
        parser.add_argument(
            "--camera_names",
            type=str,
            nargs="+",
            default=["front"],
            help="camera names used as vision inputs",
        )
        parser.add_argument(
            "--sensor_keys",
            type=str,
            nargs="+",
            default=[
                DataKey.MEASURED_TACTILE_SENSOR,
                DataKey.MEASURED_PROXIMITY_SENSOR,
            ],
            choices=DataKey.MEASURED_DATA_KEYS,
            help="sensor keys concatenated as the contrastive target",
        )
        parser.add_argument("--num_data", type=int, default=None, help="number of RMB files to use")
        parser.add_argument("--train_ratio", type=float, default=0.96, help="train split ratio")
        parser.add_argument("--val_ratio", type=float, default=None, help="validation split ratio")
        parser.add_argument("--skip", type=int, default=5, help="skip interval")
        parser.add_argument(
            "--chunk_size",
            type=int,
            default=50,
            help="number of past sensor samples per timestep (oldest to newest)",
        )
        parser.add_argument(
            "--image_size",
            type=int,
            nargs=2,
            default=[224, 224],
            help="image size as (width, height) after resize",
        )
        parser.add_argument("--batch_size", type=int, default=512, help="batch size")
        parser.add_argument("--num_epochs", type=int, default=1000, help="number of epochs")
        parser.add_argument("--lr", type=float, default=1e-4, help="learning rate")
        parser.add_argument("--weight_decay", type=float, default=1e-6, help="weight decay")
        parser.add_argument("--num_workers", type=int, default=4, help="dataloader workers")
        parser.add_argument("--seed", type=int, default=42, help="random seed")
        parser.add_argument(
            "--feature_backbone",
            type=int,
            default=18,
            choices=[18, 34, 50],
            help="ResNet feature backbone depth",
        )
        parser.add_argument(
            "--feature_norm",
            type=str,
            default="group_norm",
            choices=["group_norm", "batch_norm"],
            help="normalization used in the image tokenizer",
        )
        parser.add_argument(
            "--feature_num_groups",
            type=int,
            default=16,
            help="number of groups used when feature_norm=group_norm",
        )
        parser.add_argument(
            "--feature_weights",
            type=str,
            default="IMAGENET1K_V1",
            help="torchvision pretrained weights enum name",
        )
        parser.add_argument(
            "--feature_restore_path",
            type=str,
            default="",
            help="optional initial checkpoint for tokenizer weights",
        )
        parser.add_argument(
            "--freeze_vision",
            action="store_true",
            help="freeze the vision backbone during pretraining",
        )
        parser.add_argument("--clip_dim", type=int, default=512, help="contrastive embedding dim")
        parser.add_argument(
            "--init_logit_scale",
            type=float,
            default=float(np.log(1.0 / 0.07)),
            help=(
                "initial log-space contrastive logit scale; the effective scale is "
                "exp(init_logit_scale)"
            ),
        )
        parser.add_argument(
            "--init_logit_bias",
            type=float,
            default=-10.0,
            help="initial logit bias used by sigmoid_pairwise loss",
        )
        parser.add_argument(
            "--contrastive_loss_type",
            type=str,
            default="infonce",
            # Note: "clip"/"siglip" are kept as deprecated aliases for backward compatibility.
            # Strictly speaking, CLIP/SigLIP refer to image-language methods, so we prefer
            # the more general loss names "infonce" (symmetric InfoNCE) and
            # "sigmoid_pairwise" (pairwise sigmoid loss) for this image-sensor setting.
            choices=["infonce", "sigmoid_pairwise", "clip", "siglip"],
            help=(
                "contrastive objective used when pretrain_loss includes contrastive_loss "
                "('clip'/'siglip' are deprecated aliases of 'infonce'/'sigmoid_pairwise')"
            ),
        )
        parser.add_argument(
            "--pretrain_loss",
            type=str,
            nargs="+",
            default=["contrastive_loss"],
            choices=["contrastive_loss", "feature_regression_loss"],
            help="pretraining loss objectives",
        )
        parser.add_argument(
            "--feature_regression_weight",
            type=float,
            default=1.0,
            help="weight for feature_regression when combined with contrastive loss",
        )
        parser.add_argument(
            "--sensor_pair_contrastive_weight",
            type=float,
            default=0.0,
            help=(
                "weight for the sensor-to-sensor contrastive loss (averaged over all "
                "unordered sensor key pairs). Only takes effect when contrastive_loss "
                "is enabled and at least two sensor keys are configured. Defaults to 0.0 "
                "to preserve previous (vision<->sensor only) behavior."
            ),
        )
        parser.add_argument(
            "--sensor_mlp_hidden_dim",
            type=int,
            default=256,
            help="hidden dim of the sensor encoder MLP",
        )
        parser.add_argument(
            "--sensor_encoder_type",
            type=str,
            default="transformer",
            choices=["mlp", "transformer"],
            help="sensor encoder architecture",
        )
        parser.add_argument(
            "--sensor_transformer_dim",
            type=int,
            default=128,
            help="transformer token dim for sensor sequence encoding",
        )
        parser.add_argument(
            "--sensor_transformer_num_heads",
            type=int,
            default=8,
            help="number of attention heads in the sensor transformer encoder",
        )
        parser.add_argument(
            "--sensor_transformer_num_layers",
            type=int,
            default=4,
            help="number of layers in the sensor transformer encoder",
        )
        parser.add_argument(
            "--sensor_transformer_dropout",
            type=float,
            default=0.1,
            help="dropout used in the sensor transformer encoder",
        )
        parser.add_argument(
            "--sensor_transformer_dim_feedforward",
            type=int,
            default=512,
            help="feedforward width used in the sensor transformer encoder",
        )
        parser.add_argument("--sensor_aug_std", type=float, default=0.0, help="sensor augmentation std")
        parser.add_argument("--image_aug_std", type=float, default=0.0, help="image noise std")
        parser.add_argument(
            "--image_aug_erasing_scale",
            type=float,
            default=0.0,
            help="random erasing scale",
        )
        parser.add_argument(
            "--image_aug_color_scale",
            type=float,
            default=0.0,
            help="color augmentation scale",
        )
        parser.add_argument(
            "--image_aug_affine_scale",
            type=float,
            default=0.0,
            help="affine augmentation scale",
        )
        parser.add_argument("--save_every", type=int, default=50, help="checkpoint save interval")

        self.args = parser.parse_args(sys.argv[1:])
        if self.args.chunk_size <= 0:
            raise ValueError(f"[{self.__class__.__name__}] chunk_size must be positive.")
        if self.args.sensor_transformer_dim % self.args.sensor_transformer_num_heads != 0:
            raise ValueError(
                f"[{self.__class__.__name__}] sensor_transformer_dim must be divisible by sensor_transformer_num_heads."
            )
        if len(self.args.camera_names) == 0:
            raise ValueError(f"[{self.__class__.__name__}] camera_names must not be empty.")
        if len(self.args.sensor_keys) == 0:
            raise ValueError(f"[{self.__class__.__name__}] sensor_keys must not be empty.")
        self.args.pretrain_loss = list(dict.fromkeys(self.args.pretrain_loss))
        if self.args.feature_regression_weight < 0.0:
            raise ValueError(
                f"[{self.__class__.__name__}] feature_regression_weight must be non-negative."
            )
        if self.args.sensor_pair_contrastive_weight < 0.0:
            raise ValueError(
                f"[{self.__class__.__name__}] sensor_pair_contrastive_weight must be non-negative."
            )

        if self.args.checkpoint_dir is None:
            dataset_dirname = os.path.basename(os.path.normpath(self.args.dataset_dir))
            checkpoint_dirname = "{}_{}_{:%Y%m%d_%H%M%S}".format(
                dataset_dirname, self.__class__.__name__, datetime.datetime.now()
            )
            self.args.checkpoint_dir = os.path.normpath(
                os.path.join(
                    Path(__file__).resolve().parents[2],
                    "checkpoint",
                    self.__class__.__name__,
                    checkpoint_dirname,
                )
            )

    def setup_rmb_files(self):
        self.all_filenames = find_rmb_files(self.args.dataset_dir, num_files=self.args.num_data)
        if len(self.all_filenames) == 0:
            raise ValueError(
                f"[{self.__class__.__name__}] No RMB files found in {self.args.dataset_dir}."
            )
        random.shuffle(self.all_filenames)

    def calc_stats_from_seq(self, data_seq):
        data_min = data_seq.min(axis=0)
        data_max = data_seq.max(axis=0)
        data_range = np.clip(data_max - data_min, 1e-3, 1e10)
        data_mean = data_seq.mean(axis=0)
        data_std = np.clip(data_seq.std(axis=0), 1e-3, 1e10)
        return {
            "norm_config": {"type": "gaussian"},
            "min": data_min,
            "max": data_max,
            "range": data_range,
            "mean": data_mean,
            "std": data_std,
            "example": data_seq[0],
        }

    def setup_model_meta_info(self):
        all_sensor = {sensor_key: [] for sensor_key in self.args.sensor_keys}
        rgb_image_example = None
        episode_len_list = []
        min_saved_sensor_chunk_size = None
        per_key_saved_chunk_size = {}
        for filename in self.all_filenames:
            with RmbData(filename) as rmb_data:
                episode_len = int(rmb_data[DataKey.TIME][:: self.args.skip].shape[0])
                episode_len_list.append(episode_len)
                for sensor_key in self.args.sensor_keys:
                    all_sensor[sensor_key].append(
                        get_skipped_data_seq(rmb_data[sensor_key][:], sensor_key, self.args.skip)
                    )
                    chunk_key = get_sensor_chunk_key(sensor_key)
                    if chunk_key is None or chunk_key not in rmb_data:
                        continue

                    chunk_capacity = int(rmb_data[chunk_key].shape[-2])
                    per_key_saved_chunk_size[sensor_key] = min(
                        chunk_capacity,
                        per_key_saved_chunk_size.get(sensor_key, chunk_capacity),
                    )
                    if min_saved_sensor_chunk_size is None:
                        min_saved_sensor_chunk_size = chunk_capacity
                    else:
                        min_saved_sensor_chunk_size = min(
                            min_saved_sensor_chunk_size,
                            chunk_capacity,
                        )

                if rgb_image_example is None:
                    rgb_image_example = {
                        camera_name: rmb_data[DataKey.get_rgb_image_key(camera_name)][0]
                        for camera_name in self.args.camera_names
                        if DataKey.get_rgb_image_key(camera_name) in rmb_data
                    }

        sensor_per_key_meta = {}
        total_sensor_step_dim = 0
        for sensor_key in self.args.sensor_keys:
            sensor_seq = np.concatenate(all_sensor[sensor_key], axis=0).astype(
                np.float64,
                copy=False,
            )
            sensor_step_dim = int(sensor_seq.shape[1])
            total_sensor_step_dim += sensor_step_dim
            saved_chunk_size = per_key_saved_chunk_size.get(sensor_key)
            if (
                saved_chunk_size is not None
                and self.args.chunk_size > saved_chunk_size
            ):
                raise ValueError(
                    f"[{self.__class__.__name__}] chunk_size={self.args.chunk_size} exceeds "
                    f"saved sensor chunk capacity={saved_chunk_size} for {sensor_key}."
                )
            sensor_stats = self.calc_stats_from_seq(sensor_seq)
            sensor_stats["step_dim"] = sensor_step_dim
            sensor_stats["example"] = np.zeros(
                (self.args.chunk_size, sensor_step_dim),
                dtype=np.float64,
            )
            sensor_stats["saved_chunk_size"] = saved_chunk_size
            sensor_per_key_meta[sensor_key] = sensor_stats

        self.model_meta_info = {
            "data": {
                "name": os.path.basename(os.path.normpath(self.args.dataset_dir)),
                "skip": self.args.skip,
                "chunk_size": self.args.chunk_size,
                "image_size": list(self.args.image_size),
                "mean_episode_len": float(np.mean(episode_len_list)),
                "min_episode_len": int(np.min(episode_len_list)),
                "max_episode_len": int(np.max(episode_len_list)),
                "sensor_step_dim": total_sensor_step_dim,
                "saved_sensor_chunk_size": min_saved_sensor_chunk_size,
            },
            "policy": {
                "name": self.__class__.__name__,
                "feature_backbone": self.args.feature_backbone,
                "feature_norm": self.args.feature_norm,
                "feature_num_groups": self.args.feature_num_groups,
                "feature_weights": self.args.feature_weights,
                "feature_restore_path": self.args.feature_restore_path,
                "freeze_vision": self.args.freeze_vision,
                "clip_dim": self.args.clip_dim,
                "contrastive_loss_type": self.args.contrastive_loss_type,
                "pretrain_loss": self.args.pretrain_loss,
                "feature_regression_weight": self.args.feature_regression_weight,
                "sensor_pair_contrastive_weight": self.args.sensor_pair_contrastive_weight,
                "sensor_encoder_type": self.args.sensor_encoder_type,
                "init_logit_scale": self.args.init_logit_scale,
                "init_logit_bias": self.args.init_logit_bias,
                "sensor_mlp_hidden_dim": self.args.sensor_mlp_hidden_dim,
                "sensor_transformer_dim": self.args.sensor_transformer_dim,
                "sensor_transformer_num_heads": self.args.sensor_transformer_num_heads,
                "sensor_transformer_num_layers": self.args.sensor_transformer_num_layers,
                "sensor_transformer_dropout": self.args.sensor_transformer_dropout,
                "sensor_transformer_dim_feedforward": self.args.sensor_transformer_dim_feedforward,
            },
            "train": {
                "batch_size": self.args.batch_size,
                "num_epochs": self.args.num_epochs,
                "lr": self.args.lr,
                "weight_decay": self.args.weight_decay,
            },
            "sensor": {
                "keys": list(self.args.sensor_keys),
                "aug_std": self.args.sensor_aug_std,
                "per_key": sensor_per_key_meta,
            },
            "action": {"aug_std": 0.0},
            "image": {
                "camera_names": list(self.args.camera_names),
                "aug_std": self.args.image_aug_std,
                "aug_erasing_scale": self.args.image_aug_erasing_scale,
                "aug_color_scale": self.args.image_aug_color_scale,
                "aug_affine_scale": self.args.image_aug_affine_scale,
                "rgb_example": rgb_image_example,
                "depth_example": {},
            },
        }

    def make_dataloader(self, filenames, shuffle):
        dataset = self.DatasetClass(
            filenames, self.model_meta_info, self.args.enable_rmb_cache
        )
        persistent_workers = self.args.num_workers > 0
        dataloader_kwargs = {
            "dataset": dataset,
            "batch_size": self.args.batch_size,
            "shuffle": shuffle,
            "pin_memory": torch.cuda.is_available(),
            "num_workers": self.args.num_workers,
            "persistent_workers": persistent_workers,
        }
        if persistent_workers:
            dataloader_kwargs["prefetch_factor"] = 4
        return DataLoader(**dataloader_kwargs)

    def setup_dataset(self):
        num_files = len(self.all_filenames)
        train_num = max(int(np.clip(self.args.train_ratio, 0.0, 1.0) * num_files), 1)
        if self.args.val_ratio is None:
            val_num = max(num_files - train_num, 1)
        else:
            val_num = max(int(np.clip(self.args.val_ratio, 0.0, 1.0) * num_files), 1)

        train_filenames = self.all_filenames[:train_num]
        val_filenames = self.all_filenames[-1 * val_num :]
        self.train_dataloader = self.make_dataloader(train_filenames, shuffle=True)
        self.val_dataloader = self.make_dataloader(val_filenames, shuffle=False)
        self.history = []
        os.makedirs(self.args.checkpoint_dir, exist_ok=True)
        self.writer = SummaryWriter(self.args.checkpoint_dir)

    def setup_model(self):
        self.model = ImageAnchorPretrainModel(
            camera_names=self.args.camera_names,
            sensor_dims=OrderedDict(
                (
                    sensor_key,
                    int(self.model_meta_info["sensor"]["per_key"][sensor_key]["step_dim"]),
                )
                for sensor_key in self.model_meta_info["sensor"]["keys"]
            ),
            sensor_chunk_size=self.args.chunk_size,
            clip_dim=self.args.clip_dim,
            sensor_encoder_type=self.args.sensor_encoder_type,
            sensor_mlp_hidden_dim=self.args.sensor_mlp_hidden_dim,
            sensor_transformer_dim=self.args.sensor_transformer_dim,
            sensor_transformer_num_heads=self.args.sensor_transformer_num_heads,
            sensor_transformer_num_layers=self.args.sensor_transformer_num_layers,
            sensor_transformer_dropout=self.args.sensor_transformer_dropout,
            sensor_transformer_dim_feedforward=self.args.sensor_transformer_dim_feedforward,
            feature_backbone=self.args.feature_backbone,
            feature_norm=self.args.feature_norm,
            feature_num_groups=self.args.feature_num_groups,
            feature_weights=self.args.feature_weights,
            feature_restore_path=self.args.feature_restore_path,
            freeze_vision=self.args.freeze_vision,
            init_logit_scale=self.args.init_logit_scale,
            init_logit_bias=self.args.init_logit_bias,
        ).to(self.device)
        self.optimizer = torch.optim.AdamW(
            (param for param in self.model.parameters() if param.requires_grad),
            lr=self.args.lr,
            weight_decay=self.args.weight_decay,
        )
        self.best_info = {"epoch": -1, "val_loss": np.inf}
        self.start_epoch = 0

    def load_resume_checkpoint(self):
        if not self.args.resume_checkpoint:
            return

        checkpoint = torch.load(
            self.args.resume_checkpoint,
            map_location=self.device,
            weights_only=False,
        )
        load_result = self.model.load_state_dict(checkpoint["model"], strict=False)
        if load_result.missing_keys or load_result.unexpected_keys:
            print(
                f"[{self.__class__.__name__}] Resume checkpoint loaded with "
                f"missing_keys={load_result.missing_keys}, "
                f"unexpected_keys={load_result.unexpected_keys}"
            )
        try:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
        except ValueError as exc:
            print(
                f"[{self.__class__.__name__}] Skip optimizer restore because the "
                f"checkpoint optimizer is incompatible with the current model: {exc}"
            )
        self.start_epoch = int(checkpoint.get("epoch", -1)) + 1
        self.best_info = dict(checkpoint.get("best_info", self.best_info))
        self.history = list(checkpoint.get("history", self.history))
        print(
            f"[{self.__class__.__name__}] Resume checkpoint: {self.args.resume_checkpoint} "
            f"(start_epoch={self.start_epoch})"
        )

    def to_device(self, batch):
        if isinstance(batch, torch.Tensor):
            return batch.to(self.device, non_blocking=True)
        if isinstance(batch, dict):
            return {key: self.to_device(value) for key, value in batch.items()}
        return batch

    def count_model_parameters(self):
        total_params = sum(param.numel() for param in self.model.parameters())
        trainable_params = sum(
            param.numel() for param in self.model.parameters() if param.requires_grad
        )
        return total_params, trainable_params

    def count_module_parameters(self, module):
        total_params = sum(param.numel() for param in module.parameters())
        trainable_params = sum(
            param.numel() for param in module.parameters() if param.requires_grad
        )
        return total_params, trainable_params

    def print_run_info(self):
        total_params, trainable_params = self.count_model_parameters()
        vision_feature_total, vision_feature_trainable = self.count_module_parameters(
            self.model.vision_features
        )
        vision_projection_total, vision_projection_trainable = (
            self.count_module_parameters(self.model.vision_projections)
        )
        sensor_encoder_total, sensor_encoder_trainable = self.count_module_parameters(
            self.model.sensor_encoders
        )
        logit_scale_total = self.model.logit_scale.numel()
        logit_scale_trainable = (
            logit_scale_total if self.model.logit_scale.requires_grad else 0
        )
        logit_bias_total = self.model.logit_bias.numel()
        logit_bias_trainable = (
            logit_bias_total if self.model.logit_bias.requires_grad else 0
        )
        per_camera_feature_lines = []
        per_camera_projection_lines = []
        per_sensor_encoder_lines = []
        for camera_name in self.args.camera_names:
            feature_total, feature_trainable = self.count_module_parameters(
                self.model.vision_features[camera_name]
            )
            projection_total, projection_trainable = self.count_module_parameters(
                self.model.vision_projections[camera_name]
            )
            per_camera_feature_lines.append(
                f"    - {camera_name}: total={feature_total:.2e}, trainable={feature_trainable:.2e}"
            )
            per_camera_projection_lines.append(
                f"    - {camera_name}: total={projection_total:.2e}, trainable={projection_trainable:.2e}"
            )
        for sensor_key in self.args.sensor_keys:
            sensor_total, sensor_trainable = self.count_module_parameters(
                self.model.sensor_encoders[sensor_key]
            )
            per_sensor_encoder_lines.append(
                f"    - {sensor_key}: total={sensor_total:.2e}, trainable={sensor_trainable:.2e}"
            )
        print(
            f"[{self.__class__.__name__}] Image backbone\n"
            f"  - device: {self.device}\n"
            f"  - dataset dir: {self.args.dataset_dir}\n"
            f"  - checkpoint dir: {self.args.checkpoint_dir}\n"
            f"  - train files: {len(self.train_dataloader.dataset.filenames)}, val files: {len(self.val_dataloader.dataset.filenames)}\n"
            f"  - train steps: {len(self.train_dataloader.dataset)}, val steps: {len(self.val_dataloader.dataset)}\n"
            f"  - camera names: {self.args.camera_names}\n"
            f"  - sensor keys: {self.args.sensor_keys}\n"
            f"  - image size: {self.args.image_size}, skip: {self.args.skip}, chunk size: {self.args.chunk_size}\n"
            f"  - feature backbone: resnet{self.args.feature_backbone} ({self.args.feature_norm}), freeze={self.args.freeze_vision}\n"
            f"  - clip dim: {self.args.clip_dim}, sensor encoder: {self.args.sensor_encoder_type}\n"
            f"  - pretrain loss: {self.args.pretrain_loss}, contrastive loss type: {self.args.contrastive_loss_type}, feature regression weight: {self.args.feature_regression_weight}\n"
            f"  - sensor pair contrastive weight: {self.args.sensor_pair_contrastive_weight}\n"

            f"  - sensor MLP hidden dim: {self.args.sensor_mlp_hidden_dim}, sensor transformer dim: {self.args.sensor_transformer_dim}\n"
            f"  - parameter size: total={total_params:.2e}, trainable={trainable_params:.2e}\n"
            f"  - vision features: total={vision_feature_total:.2e}, trainable={vision_feature_trainable:.2e}\n"
            f"  - vision projections: total={vision_projection_total:.2e}, trainable={vision_projection_trainable:.2e}\n"
            f"  - sensor encoders: total={sensor_encoder_total:.2e}, trainable={sensor_encoder_trainable:.2e}\n"
            f"  - logit scale: total={logit_scale_total:.2e}, trainable={logit_scale_trainable:.2e}\n"
            f"  - logit bias: total={logit_bias_total:.2e}, trainable={logit_bias_trainable:.2e}\n"
            f"  - vision features by camera:\n{chr(10).join(per_camera_feature_lines)}\n"
            f"  - vision projections by camera:\n{chr(10).join(per_camera_projection_lines)}\n"
            f"  - sensor encoders by key:\n{chr(10).join(per_sensor_encoder_lines)}\n"
            f"  - batch size: {self.args.batch_size}, num epochs: {self.args.num_epochs}, lr: {self.args.lr:.0e}"
        )

    def compute_loss(self, batch):
        use_contrastive = "contrastive_loss" in self.args.pretrain_loss
        use_feature_regression = "feature_regression_loss" in self.args.pretrain_loss

        if use_feature_regression and not use_contrastive:
            with torch.no_grad():
                image_embeddings = self.model.encode_images(batch["images"])
        else:
            image_embeddings = self.model.encode_images(batch["images"])
        sensor_embeddings = self.model.encode_sensor(batch["sensor"])

        loss_terms = {}
        canonical_loss_type = None
        if use_contrastive:
            canonical_loss_type = CONTRASTIVE_LOSS_ALIASES.get(
                self.args.contrastive_loss_type
            )

            # InfoNCE / CLIP symmetric cross-entropy loss between vision and each sensor modality.
            if canonical_loss_type == "infonce":
                contrastive_loss = compute_multi_sensor_infonce_loss(
                    image_embeddings,
                    sensor_embeddings,
                    self.model.logit_scale,
                )
            
            # Sigmoid pairwise loss between vision and each sensor modality.
            elif canonical_loss_type == "sigmoid_pairwise":
                contrastive_loss = compute_multi_sensor_sigmoid_pairwise_loss(
                    image_embeddings,
                    sensor_embeddings,
                    self.model.logit_scale,
                    self.model.logit_bias,
                )
            else:
                raise ValueError(
                    f"Unsupported contrastive_loss_type: {self.args.contrastive_loss_type}"
                )
            loss_terms["contrastive_loss"] = contrastive_loss

        # Sensor-to-sensor contrastive term (multi-sensor only, opt-in).
        sensor_pair_loss = None
        if (
            use_contrastive
            and self.args.sensor_pair_contrastive_weight > 0.0
            and len(sensor_embeddings) >= 2
        ):
            # InfoNCE loss between each unordered pair of sensor modalities.
            if canonical_loss_type == "infonce":
                sensor_pair_loss = compute_sensor_pair_infonce_loss(
                    sensor_embeddings,
                    self.model.logit_scale,
                )

            # Sigmoid pairwise loss between each unordered pair of sensor modalities.
            elif canonical_loss_type == "sigmoid_pairwise":
                sensor_pair_loss = compute_sensor_pair_sigmoid_pairwise_loss(
                    sensor_embeddings,
                    self.model.logit_scale,
                    self.model.logit_bias,
                )
            if sensor_pair_loss is not None:
                loss_terms["sensor_pair_contrastive_loss"] = sensor_pair_loss

        if use_feature_regression:
            feature_regression_loss = compute_multi_sensor_feature_regression_loss(
                image_embeddings,
                sensor_embeddings,
            )
            loss_terms["feature_regression_loss"] = feature_regression_loss

        loss = 0.0
        if use_contrastive:
            loss = loss + loss_terms["contrastive_loss"]
        if sensor_pair_loss is not None:
            loss = loss + (
                self.args.sensor_pair_contrastive_weight
                * loss_terms["sensor_pair_contrastive_loss"]
            )
        if use_feature_regression:
            feature_regression_loss = loss_terms["feature_regression_loss"]
            if use_contrastive:
                feature_regression_loss = (
                    self.args.feature_regression_weight * feature_regression_loss
                )
            loss = loss + feature_regression_loss

        loss_terms["loss"] = loss
        return loss, loss_terms

    def get_total_memory_usage(self):
        process = psutil.Process()
        return process.memory_info().rss

    def log_epoch_summary(self, label, epoch, values):
        if label == "train":
            gpu_usage = 0.0
            if torch.cuda.is_available():
                gpu_usage = torch.cuda.max_memory_reserved() / 1024**3
            self.writer.add_scalar("GPU_usage [GB]/train", gpu_usage, epoch)
            self.writer.add_scalar(
                "RAM_usage [GB]/train",
                self.get_total_memory_usage() / 1024**3,
                epoch,
            )
            self.writer.add_scalar("best_epoch/train", self.best_info["epoch"], epoch)

        for key, value in values.items():
            self.writer.add_scalar(f"{key}/{label}", value, epoch)

    def _build_pretrain_checkpoint(self, epoch_summary):
        export_bundle = self.model.export_feature_checkpoint()
        return {
            "checkpoint_kind": "fingertip_sensor_pretrain",
            "checkpoint_version": 3,
            "saved_at": datetime.datetime.now().isoformat(),
            "epoch": int(epoch_summary["epoch"]),
            "train_loss": float(epoch_summary["train_loss"]),
            "val_loss": float(epoch_summary["val_loss"]),
            "logit_scale": float(export_bundle["logit_scale"]),
            "logit_bias": float(export_bundle["logit_bias"]),
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "best_info": self.best_info,
            "history": self.history,
            "model_meta_info": self.model_meta_info,
            "run_args": vars(self.args).copy(),
            "restore_path_hint": (
                "Use this pretrain checkpoint directly with "
                "--feature_restore_path for FingertipSensorPolicy."
            ),
            "features": export_bundle["features"],
            "vision_projection": export_bundle["vision_projection"],
            "sensor_encoders": export_bundle["sensor_encoders"],
            "export_camera_names": list(self.args.camera_names),
            "export_sensor_keys": list(self.args.sensor_keys),
            "export_image_size": list(self.args.image_size),
        }

    def save_artifacts(self, suffix, epoch_summary):
        os.makedirs(self.args.checkpoint_dir, exist_ok=True)

        pretrain_ckpt = self._build_pretrain_checkpoint(epoch_summary)
        pretrain_ckpt_path = os.path.join(
            self.args.checkpoint_dir, f"pretrain_{suffix}.ckpt"
        )
        torch.save(pretrain_ckpt, pretrain_ckpt_path)

    def save_metadata(self):
        os.makedirs(self.args.checkpoint_dir, exist_ok=True)
        with open(
            os.path.join(self.args.checkpoint_dir, "model_meta_info.pkl"), "wb"
        ) as f:
            pickle.dump(self.model_meta_info, f)
        with open(os.path.join(self.args.checkpoint_dir, "history.pkl"), "wb") as f:
            pickle.dump(self.history, f)

    def run_epoch(self, dataloader, training):
        self.model.train(training)
        batch_metrics = {}

        context = torch.enable_grad() if training else torch.inference_mode()
        with context:
            for batch in dataloader:
                batch = self.to_device(batch)
                loss, loss_terms = self.compute_loss(batch)
                if training:
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    self.optimizer.step()

                for key, value in loss_terms.items():
                    batch_metrics.setdefault(key, []).append(
                        float(value.detach().cpu().item())
                    )

        return {
            key: float(np.mean(values)) for key, values in batch_metrics.items()
        }

    def run(self):
        self.save_metadata()
        self.print_run_info()

        for epoch in tqdm(range(self.start_epoch, self.args.num_epochs)):
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            train_metrics = self.run_epoch(self.train_dataloader, training=True)
            val_metrics = self.run_epoch(self.val_dataloader, training=False)
            train_loss = train_metrics["loss"]
            val_loss = val_metrics["loss"]
            logit_scale = float(
                torch.clamp(self.model.logit_scale.exp(), max=100.0).item()
            )
            logit_bias = float(self.model.logit_bias.item())

            epoch_summary = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "logit_scale": logit_scale,
                "logit_bias": logit_bias,
            }
            epoch_summary.update(
                {
                    f"train_{key}": value
                    for key, value in train_metrics.items()
                    if key != "loss"
                }
            )
            epoch_summary.update(
                {
                    f"val_{key}": value
                    for key, value in val_metrics.items()
                    if key != "loss"
                }
            )
            self.history.append(epoch_summary)
            metric_msg = ""
            for key in ("contrastive_loss", "feature_regression_loss"):
                if key in train_metrics:
                    metric_msg += (
                        f" train_{key}={train_metrics[key]:.4f}"
                        f" val_{key}={val_metrics[key]:.4f}"
                    )
            tqdm.write(
                f"[{self.__class__.__name__}] epoch={epoch:04d} "
                f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                f"logit_scale={logit_scale:.3f} logit_bias={logit_bias:.3f}{metric_msg}"
            )

            if val_loss < self.best_info["val_loss"]:
                self.best_info = {"epoch": epoch, "val_loss": val_loss}
                self.save_artifacts("best", epoch_summary)

            self.log_epoch_summary(
                "train",
                epoch,
                {
                    "loss": train_loss,
                    "logit_scale": logit_scale,
                    "logit_bias": logit_bias,
                    **{
                        key: value
                        for key, value in train_metrics.items()
                        if key != "loss"
                    },
                },
            )
            self.log_epoch_summary(
                "val",
                epoch,
                {
                    "loss": val_loss,
                    **{
                        key: value
                        for key, value in val_metrics.items()
                        if key != "loss"
                    },
                },
            )

            if ((epoch + 1) % self.args.save_every) == 0:
                self.save_artifacts(f"epoch{epoch:04d}", epoch_summary)

            self.save_metadata()

        self.save_artifacts("last", self.history[-1])
        self.save_metadata()
        print(
            f"[{self.__class__.__name__}] Best val loss: "
            f"{self.best_info['val_loss']:.4f} at epoch {self.best_info['epoch']}"
        )

    def close(self):
        if hasattr(self, "writer"):
            self.writer.close()

