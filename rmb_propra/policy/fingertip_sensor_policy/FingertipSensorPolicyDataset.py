import cv2
import numpy as np
import torch

from robo_manip_baselines.common import (
    DataKey,
    DatasetBase,
    DpStyleDatasetMixin,
    RmbData,
    get_skipped_data_seq,
)
from robo_manip_baselines.common.utils.DataUtils import normalize_data

from ...common.DataUtils import get_task_desc_from_rmb_data
from ...models.ImageEncoder import normalize_rgb_tensor
from .FingertipSensorPolicy import get_sensor_meta_info
from .SensorComponents import (
    build_episode_key_sets,
    load_sensor_history_from_rmb_data,
)


class FingertipSensorPolicyDataset(DatasetBase, DpStyleDatasetMixin):
    """Dataset for chunked FingertipSensorPolicy training on RMB episodes."""

    def setup_variables(self):
        self.setup_dp_style_chunk()
        self.episode_keys = build_episode_key_sets(self.filenames)

    def __len__(self):
        return len(self.chunk_info_list)

    def __getitem__(self, chunk_idx):
        skip = self.model_meta_info["data"]["skip"]
        horizon = self.model_meta_info["data"]["horizon"]
        n_obs_steps = self.model_meta_info["data"]["n_obs_steps"]
        n_action_steps = self.model_meta_info["data"]["n_action_steps"]
        image_size = tuple(self.model_meta_info["data"]["image_size"])
        action_dim = len(self.model_meta_info["action"]["example"])
        language_conditioned = self.model_meta_info["policy"].get(
            "language_conditioned", True
        )
        episode_idx, start_time_idx = self.chunk_info_list[chunk_idx]

        raw_time_idxes = np.arange(start_time_idx, start_time_idx + horizon)
        sensor_history = None
        sensor_meta = get_sensor_meta_info(self.model_meta_info)
        # Resize during decoding so that the RmbData cache holds image_size frames
        # instead of full-resolution ones (ignored for the single-HDF5 format,
        # which is why the resize fallback below is kept).
        with RmbData(
            self.filenames[episode_idx], self.enable_rmb_cache, image_size=image_size
        ) as rmb_data:
            episode_len = rmb_data[DataKey.TIME][::skip].shape[0]
            time_idxes = np.clip(raw_time_idxes, 0, episode_len - 1)
            task_idx = 0
            if language_conditioned:
                task_desc = get_task_desc_from_rmb_data(rmb_data)
                task_idx = self.model_meta_info["data"]["task_desc_list"].index(task_desc)

            if len(self.model_meta_info["state"]["keys"]) == 0:
                state_seq = np.zeros((horizon, 0), dtype=np.float64)
            else:
                state_seq = np.concatenate(
                    [
                        get_skipped_data_seq(rmb_data[key][:], key, skip)[time_idxes]
                        for key in self.model_meta_info["state"]["keys"]
                    ],
                    axis=1,
                )

            action_seq = np.concatenate(
                [
                    get_skipped_data_seq(rmb_data[key][:], key, skip)[time_idxes]
                    for key in self.model_meta_info["action"]["keys"]
                ],
                axis=1,
            )
            # Only the first n_obs_steps frames of the horizon are consumed by the
            # policy, so slice before copying and resizing the rest of the chunk.
            # Decoding the strided episode in one call keeps a single cache entry per
            # episode and camera, which amortizes across every chunk of that episode;
            # per-frame decoding instead pays a seek per frame and blows up the cache.
            obs_time_idxes = time_idxes[:n_obs_steps]
            images = np.stack(
                [
                    rmb_data[DataKey.get_rgb_image_key(camera_name)][::skip][
                        obs_time_idxes
                    ]
                    for camera_name in self.model_meta_info["image"]["camera_names"]
                ],
                axis=0,
            )
            sensor_keys = sensor_meta.get("keys", [])
            if len(sensor_keys) > 0:
                current_time_idx = int(time_idxes[n_obs_steps - 1])
                if len(sensor_meta.get("per_key", {})) > 0:
                    sensor_history = {
                        key: normalize_data(
                            load_sensor_history_from_rmb_data(
                                rmb_data,
                                key,
                                current_time_idx,
                                skip,
                                self.model_meta_info["data"]["sensor_chunk_size"],
                                available_keys=self.episode_keys[episode_idx],
                            ),
                            sensor_meta["per_key"][key],
                        )
                        for key in sensor_keys
                    }
                else:
                    sensor_history = np.concatenate(
                        [
                            load_sensor_history_from_rmb_data(
                                rmb_data,
                                key,
                                current_time_idx,
                                skip,
                                self.model_meta_info["data"]["sensor_chunk_size"],
                                available_keys=self.episode_keys[episode_idx],
                            )
                            for key in sensor_keys
                        ],
                        axis=1,
                    )
                    sensor_history = normalize_data(sensor_history, sensor_meta)

        if images.shape[-3:-1] != image_size[::-1]:
            flat_images = images.reshape(-1, *images.shape[-3:])
            flat_images = np.array(
                [cv2.resize(image, image_size) for image in flat_images]
            )
            images = flat_images.reshape(
                images.shape[0], images.shape[1], image_size[1], image_size[0], 3
            )

        current_obs_idx = n_obs_steps - 1
        state_history = state_seq[:n_obs_steps]
        image_history = images  # already limited to n_obs_steps frames
        action_chunk = action_seq[current_obs_idx : current_obs_idx + n_action_steps]

        raw_action_idxes = raw_time_idxes[current_obs_idx : current_obs_idx + n_action_steps]
        valid_mask = (
            (raw_action_idxes >= 0) & (raw_action_idxes < episode_len)
        ).astype(np.float32)
        action_mask = np.repeat(valid_mask[:, None], action_dim, axis=1)

        state_history, action_chunk, image_history = self.pre_convert_data(
            state_history, action_chunk, image_history
        )

        state_tensor = torch.tensor(state_history, dtype=torch.float32)
        action_tensor = torch.tensor(action_chunk, dtype=torch.float32)
        images_tensor = torch.tensor(image_history, dtype=torch.uint8)
        action_mask_tensor = torch.tensor(action_mask, dtype=torch.float32)
        if sensor_history is None:
            sensor_tensor = None
        elif isinstance(sensor_history, dict):
            sensor_tensor = {
                key: torch.tensor(value, dtype=torch.float32)
                for key, value in sensor_history.items()
            }
        else:
            sensor_tensor = torch.tensor(sensor_history, dtype=torch.float32)

        state_tensor, action_tensor, images_tensor = self.augment_data(
            state_tensor, action_tensor, images_tensor
        )
        images_tensor = normalize_rgb_tensor(images_tensor)
        if sensor_tensor is not None and sensor_meta["aug_std"] > 0.0:
            if isinstance(sensor_tensor, dict):
                sensor_tensor = {
                    key: value + sensor_meta["aug_std"] * torch.randn_like(value)
                    for key, value in sensor_tensor.items()
                }
            else:
                sensor_tensor += sensor_meta["aug_std"] * torch.randn_like(sensor_tensor)

        data = {
            "obs": {},
            "action": action_tensor,
            "action_mask": action_mask_tensor,
            "task_idx": torch.tensor(task_idx, dtype=torch.long),
        }
        if len(self.model_meta_info["state"]["keys"]) > 0:
            data["obs"]["state"] = state_tensor
        if sensor_tensor is not None:
            data["obs"]["sensor"] = sensor_tensor
        for camera_idx, camera_name in enumerate(
            self.model_meta_info["image"]["camera_names"]
        ):
            data["obs"][DataKey.get_rgb_image_key(camera_name)] = images_tensor[
                camera_idx
            ]

        return data

