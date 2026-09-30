import argparse
import datetime
import os
import pickle
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from robo_manip_baselines.common import (
    DataKey,
    DatasetBase,
    RmbData,
    find_rmb_files,
    get_skipped_data_seq,
    set_random_seed,
)

from ...models.ImageEncoder import ResNetTokenizer, normalize_rgb_tensor


class PretrainDiTBlockPolicyDataset(DatasetBase):
    def setup_variables(self):
        skip = self.model_meta_info["data"]["skip"]
        self.episode_lengths = []
        for filename in self.filenames:
            with RmbData(filename, self.enable_rmb_cache) as rmb_data:
                self.episode_lengths.append(int(rmb_data[DataKey.TIME][::skip].shape[0]))

        self.cumulative_lengths = np.cumsum(self.episode_lengths, dtype=np.int64)

    def __len__(self):
        if len(self.cumulative_lengths) == 0:
            return 0
        return int(self.cumulative_lengths[-1])

    def _resolve_global_index(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)

        episode_idx = int(np.searchsorted(self.cumulative_lengths, index, side="right"))
        prev_total = 0 if episode_idx == 0 else int(self.cumulative_lengths[episode_idx - 1])
        time_idx = int(index - prev_total)
        return episode_idx, time_idx

    def __getitem__(self, index):
        skip = self.model_meta_info["data"]["skip"]
        image_size = tuple(self.model_meta_info["data"]["image_size"])
        camera_names = self.model_meta_info["image"]["camera_names"]
        sensor_keys = self.model_meta_info["state"]["keys"]
        episode_idx, time_idx = self._resolve_global_index(index)

        with RmbData(self.filenames[episode_idx], self.enable_rmb_cache) as rmb_data:
            sensor = np.concatenate(
                [
                    get_skipped_data_seq(rmb_data[key][:], key, skip)[time_idx]
                    for key in sensor_keys
                ],
                axis=0,
            )
            images = np.stack(
                [
                    get_skipped_data_seq(
                        rmb_data[DataKey.get_rgb_image_key(camera_name)][:],
                        DataKey.get_rgb_image_key(camera_name),
                        skip,
                    )[time_idx]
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

        sensor, _, images = self.pre_convert_data(sensor, None, images)
        sensor_tensor = torch.tensor(sensor, dtype=torch.float32)
        images_tensor = torch.tensor(images, dtype=torch.uint8)
        sensor_tensor, _, images_tensor = self.augment_data(sensor_tensor, None, images_tensor)
        images_tensor = normalize_rgb_tensor(images_tensor)

        return {
            "sensor": sensor_tensor,
            "images": images_tensor,
        }


class ClipProjectionHead(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        return F.normalize(self.linear(x), dim=-1)


class SensorMLPEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


class DiTBlockPretrainModel(nn.Module):
    def __init__(
        self,
        *,
        sensor_dim,
        clip_dim,
        sensor_hidden_dim,
        feature_backbone,
        feature_norm,
        feature_num_groups,
        feature_weights,
        feature_restore_path,
    ):
        super().__init__()

        self.features = ResNetTokenizer(
            size=feature_backbone,
            norm_name=feature_norm,
            num_groups=feature_num_groups,
            weights=feature_weights,
            restore_path=feature_restore_path,
        )
        self.vision_projection = ClipProjectionHead(self.features.embed_dim, clip_dim)
        self.sensor_encoder = SensorMLPEncoder(sensor_dim, sensor_hidden_dim, clip_dim)
        self.logit_scale = nn.Parameter(
            torch.tensor(np.log(1.0 / 0.07), dtype=torch.float32)
        )

    def encode_images(self, images):
        batch_size, n_cameras = images.shape[:2]
        image_features = self.features(images.reshape(-1, *images.shape[2:])).squeeze(1)
        image_embeddings = self.vision_projection(image_features)
        return image_embeddings.view(batch_size, n_cameras, -1)

    def encode_sensor(self, sensor):
        return self.sensor_encoder(sensor)

    def export_feature_checkpoint(self):
        return {
            "features": self.features.state_dict(),
            "vision_projection": self.vision_projection.state_dict(),
            "sensor_encoder": self.sensor_encoder.state_dict(),
            "logit_scale": float(self.logit_scale.detach().exp().cpu().item()),
        }


def compute_clip_loss(image_embeddings, sensor_embeddings, logit_scale):
    batch_size, n_cameras, _ = image_embeddings.shape
    labels = torch.arange(batch_size, device=image_embeddings.device)
    scale = torch.clamp(logit_scale.exp(), max=100.0)

    per_camera_losses = []
    for camera_idx in range(n_cameras):
        logits = scale * image_embeddings[:, camera_idx] @ sensor_embeddings.T
        image_loss = F.cross_entropy(logits, labels)
        sensor_loss = F.cross_entropy(logits.T, labels)
        per_camera_losses.append(0.5 * (image_loss + sensor_loss))

    per_camera_losses = torch.stack(per_camera_losses)
    return per_camera_losses.mean(), per_camera_losses


class PretrainDiTBlockPolicy:
    DatasetClass = PretrainDiTBlockPolicyDataset

    @property
    def policy_name(self):
        return "DiTBlockPolicy"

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
        parser.add_argument("--skip", type=int, default=3, help="skip interval")
        parser.add_argument(
            "--image_size",
            type=int,
            nargs=2,
            default=[224, 224],
            help="image size as (width, height) after resize",
        )
        parser.add_argument("--batch_size", type=int, default=128, help="batch size")
        parser.add_argument("--num_epochs", type=int, default=100, help="number of epochs")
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
        parser.add_argument("--clip_dim", type=int, default=256, help="contrastive embedding dim")
        parser.add_argument(
            "--sensor_hidden_dim",
            type=int,
            default=256,
            help="hidden dim of the sensor encoder MLP",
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
        if len(self.args.camera_names) == 0:
            raise ValueError(f"[{self.__class__.__name__}] camera_names must not be empty.")
        if len(self.args.sensor_keys) == 0:
            raise ValueError(f"[{self.__class__.__name__}] sensor_keys must not be empty.")

        if self.args.checkpoint_dir is None:
            dataset_dirname = os.path.basename(os.path.normpath(self.args.dataset_dir))
            checkpoint_dirname = "{}_{}_{:%Y%m%d_%H%M%S}".format(
                dataset_dirname, "PretrainDiTBlockPolicy", datetime.datetime.now()
            )
            self.args.checkpoint_dir = os.path.normpath(
                os.path.join(
                    Path(__file__).resolve().parents[3],
                    "checkpoint",
                    "PretrainDiTBlockPolicy",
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
        all_sensor = []
        rgb_image_example = None
        episode_len_list = []
        for filename in self.all_filenames:
            with RmbData(filename) as rmb_data:
                episode_len = int(rmb_data[DataKey.TIME][:: self.args.skip].shape[0])
                episode_len_list.append(episode_len)
                sensor = np.concatenate(
                    [
                        get_skipped_data_seq(rmb_data[key][:], key, self.args.skip)
                        for key in self.args.sensor_keys
                    ],
                    axis=1,
                )
                all_sensor.append(sensor)
                if rgb_image_example is None:
                    rgb_image_example = {
                        camera_name: rmb_data[DataKey.get_rgb_image_key(camera_name)][0]
                        for camera_name in self.args.camera_names
                        if DataKey.get_rgb_image_key(camera_name) in rmb_data
                    }

        all_sensor = np.concatenate(all_sensor, axis=0).astype(np.float64, copy=False)
        self.model_meta_info = {
            "data": {
                "name": os.path.basename(os.path.normpath(self.args.dataset_dir)),
                "skip": self.args.skip,
                "image_size": list(self.args.image_size),
                "mean_episode_len": float(np.mean(episode_len_list)),
                "min_episode_len": int(np.min(episode_len_list)),
                "max_episode_len": int(np.max(episode_len_list)),
            },
            "policy": {
                "name": "PretrainDiTBlockPolicy",
                "feature_backbone": self.args.feature_backbone,
                "feature_norm": self.args.feature_norm,
                "feature_num_groups": self.args.feature_num_groups,
                "feature_weights": self.args.feature_weights,
                "feature_restore_path": self.args.feature_restore_path,
                "clip_dim": self.args.clip_dim,
                "sensor_hidden_dim": self.args.sensor_hidden_dim,
            },
            "train": {
                "batch_size": self.args.batch_size,
                "num_epochs": self.args.num_epochs,
                "lr": self.args.lr,
                "weight_decay": self.args.weight_decay,
            },
            "state": {
                "keys": list(self.args.sensor_keys),
                "aug_std": self.args.sensor_aug_std,
                **self.calc_stats_from_seq(all_sensor),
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

    def setup_model(self):
        sensor_dim = len(self.model_meta_info["state"]["example"])
        self.model = DiTBlockPretrainModel(
            sensor_dim=sensor_dim,
            clip_dim=self.args.clip_dim,
            sensor_hidden_dim=self.args.sensor_hidden_dim,
            feature_backbone=self.args.feature_backbone,
            feature_norm=self.args.feature_norm,
            feature_num_groups=self.args.feature_num_groups,
            feature_weights=self.args.feature_weights,
            feature_restore_path=self.args.feature_restore_path,
        ).to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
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
        self.model.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.start_epoch = int(checkpoint.get("epoch", -1)) + 1
        self.best_info = dict(checkpoint.get("best_info", self.best_info))
        self.history = list(checkpoint.get("history", self.history))
        print(
            f"[{self.__class__.__name__}] Resume checkpoint: {self.args.resume_checkpoint} "
            f"(start_epoch={self.start_epoch})"
        )

    def to_device(self, batch):
        return {
            key: value.to(self.device, non_blocking=True)
            if isinstance(value, torch.Tensor)
            else value
            for key, value in batch.items()
        }

    def print_run_info(self):
        print(
            f"[{self.__class__.__name__}] Pretrain DiT image backbone\n"
            f"  - device: {self.device}\n"
            f"  - dataset dir: {self.args.dataset_dir}\n"
            f"  - checkpoint dir: {self.args.checkpoint_dir}\n"
            f"  - train files: {len(self.train_dataloader.dataset.filenames)}, val files: {len(self.val_dataloader.dataset.filenames)}\n"
            f"  - train steps: {len(self.train_dataloader.dataset)}, val steps: {len(self.val_dataloader.dataset)}\n"
            f"  - camera names: {self.args.camera_names}\n"
            f"  - sensor keys: {self.args.sensor_keys}\n"
            f"  - image size: {self.args.image_size}, skip: {self.args.skip}\n"
            f"  - feature backbone: resnet{self.args.feature_backbone} ({self.args.feature_norm})\n"
            f"  - clip dim: {self.args.clip_dim}, sensor hidden dim: {self.args.sensor_hidden_dim}\n"
            f"  - batch size: {self.args.batch_size}, num epochs: {self.args.num_epochs}, lr: {self.args.lr}"
        )

    def compute_loss(self, batch):
        image_embeddings = self.model.encode_images(batch["images"])
        sensor_embeddings = self.model.encode_sensor(batch["sensor"])
        return compute_clip_loss(image_embeddings, sensor_embeddings, self.model.logit_scale)

    def save_artifacts(self, suffix, epoch, val_loss):
        os.makedirs(self.args.checkpoint_dir, exist_ok=True)

        pretrain_ckpt = {
            "epoch": epoch,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "best_info": self.best_info,
            "history": self.history,
            "model_meta_info": self.model_meta_info,
        }
        pretrain_ckpt_path = os.path.join(
            self.args.checkpoint_dir, f"pretrain_{suffix}.ckpt"
        )
        torch.save(pretrain_ckpt, pretrain_ckpt_path)

        feature_ckpt = self.model.export_feature_checkpoint()
        feature_ckpt.update(
            {
                "epoch": epoch,
                "val_loss": float(val_loss),
                "camera_names": list(self.args.camera_names),
                "sensor_keys": list(self.args.sensor_keys),
                "image_size": list(self.args.image_size),
            }
        )
        feature_ckpt_path = os.path.join(
            self.args.checkpoint_dir, f"feature_{suffix}.ckpt"
        )
        torch.save(feature_ckpt, feature_ckpt_path)

    def save_metadata(self):
        os.makedirs(self.args.checkpoint_dir, exist_ok=True)
        with open(os.path.join(self.args.checkpoint_dir, "model_meta_info.pkl"), "wb") as f:
            pickle.dump(self.model_meta_info, f)
        with open(os.path.join(self.args.checkpoint_dir, "history.pkl"), "wb") as f:
            pickle.dump(self.history, f)

    def run_epoch(self, dataloader, training):
        self.model.train(training)
        batch_losses = []

        context = torch.enable_grad() if training else torch.inference_mode()
        with context:
            for batch in dataloader:
                batch = self.to_device(batch)
                loss, _ = self.compute_loss(batch)
                if training:
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    self.optimizer.step()
                batch_losses.append(float(loss.detach().cpu().item()))

        return float(np.mean(batch_losses))

    def run(self):
        self.save_metadata()
        self.print_run_info()

        for epoch in tqdm(range(self.start_epoch, self.args.num_epochs)):
            train_loss = self.run_epoch(self.train_dataloader, training=True)
            val_loss = self.run_epoch(self.val_dataloader, training=False)
            logit_scale = float(torch.clamp(self.model.logit_scale.exp(), max=100.0).item())

            epoch_summary = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "logit_scale": logit_scale,
            }
            self.history.append(epoch_summary)
            print(
                f"[{self.__class__.__name__}] epoch={epoch:04d} "
                f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                f"logit_scale={logit_scale:.3f}"
            )

            if val_loss < self.best_info["val_loss"]:
                self.best_info = {"epoch": epoch, "val_loss": val_loss}
                self.save_artifacts("best", epoch, val_loss)

            if ((epoch + 1) % self.args.save_every) == 0:
                self.save_artifacts(f"epoch{epoch:04d}", epoch, val_loss)

            self.save_metadata()

        last_epoch = self.args.num_epochs - 1
        self.save_artifacts("last", last_epoch, self.history[-1]["val_loss"])
        self.save_metadata()
        print(
            f"[{self.__class__.__name__}] Best val loss: "
            f"{self.best_info['val_loss']:.4f} at epoch {self.best_info['epoch']}"
        )

    def close(self):
        pass

