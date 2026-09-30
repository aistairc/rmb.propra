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

from ...common.DataUtils import get_task_desc_from_rmb_data
from ...models.ImageEncoder import normalize_rgb_tensor


class DiTBlockPolicyDataset(DatasetBase, DpStyleDatasetMixin):
    """Dataset for chunked DiT policy training on RMB episodes."""

    def setup_variables(self):
        self.setup_dp_style_chunk()

    def __len__(self):
        return len(self.chunk_info_list)

    def __getitem__(self, chunk_idx):
        skip = self.model_meta_info["data"]["skip"]
        horizon = self.model_meta_info["data"]["horizon"]
        n_obs_steps = self.model_meta_info["data"]["n_obs_steps"]
        n_action_steps = self.model_meta_info["data"]["n_action_steps"]
        image_size = tuple(self.model_meta_info["data"]["image_size"])
        action_dim = len(self.model_meta_info["action"]["example"])
        episode_idx, start_time_idx = self.chunk_info_list[chunk_idx]

        raw_time_idxes = np.arange(start_time_idx, start_time_idx + horizon)
        # Resize during decoding so that the RmbData cache holds image_size frames
        # instead of full-resolution ones (ignored for the single-HDF5 format,
        # which is why the resize fallback below is kept).
        with RmbData(
            self.filenames[episode_idx], self.enable_rmb_cache, image_size=image_size
        ) as rmb_data:
            episode_len = rmb_data[DataKey.TIME][::skip].shape[0]
            time_idxes = np.clip(raw_time_idxes, 0, episode_len - 1)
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

        if images.shape[-3:-1] != image_size[::-1]:
            flat_images = images.reshape(-1, *images.shape[-3:])
            flat_images = np.array(
                [cv2.resize(image, image_size) for image in flat_images]
            )
            images = flat_images.reshape(
                images.shape[0], images.shape[1], image_size[1], image_size[0], 3
            )

        current_obs_idx = n_obs_steps - 1
        current_state = state_seq[current_obs_idx]
        image_history = images  # already limited to n_obs_steps frames
        action_chunk = action_seq[current_obs_idx : current_obs_idx + n_action_steps]

        raw_action_idxes = raw_time_idxes[current_obs_idx : current_obs_idx + n_action_steps]
        valid_mask = (
            (raw_action_idxes >= 0) & (raw_action_idxes < episode_len)
        ).astype(np.float32)
        action_mask = np.repeat(valid_mask[:, None], action_dim, axis=1)

        current_state, action_chunk, image_history = self.pre_convert_data(
            current_state, action_chunk, image_history
        )

        state_tensor = torch.tensor(current_state, dtype=torch.float32)
        action_tensor = torch.tensor(action_chunk, dtype=torch.float32)
        images_tensor = torch.tensor(image_history, dtype=torch.uint8)
        action_mask_tensor = torch.tensor(action_mask, dtype=torch.float32)

        state_tensor, action_tensor, images_tensor = self.augment_data(
            state_tensor, action_tensor, images_tensor
        )
        images_tensor = normalize_rgb_tensor(images_tensor)

        data = {
            "obs": {},
            "action": action_tensor,
            "action_mask": action_mask_tensor,
            "task_idx": torch.tensor(task_idx, dtype=torch.long),
        }
        if len(self.model_meta_info["state"]["keys"]) > 0:
            data["obs"]["state"] = state_tensor
        for camera_idx, camera_name in enumerate(
            self.model_meta_info["image"]["camera_names"]
        ):
            data["obs"][DataKey.get_rgb_image_key(camera_name)] = images_tensor[
                camera_idx
            ]

        return data
