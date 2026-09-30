import os
import pickle
from collections import OrderedDict
from collections.abc import Mapping

import numpy as np
import torch
import torch.nn as nn

from robo_manip_baselines.common import DataKey

from ...models.DiT import DiTDiffusionPolicy
from ...models.ImageEncoder import ResNet18TokenBackbone
from .SensorComponents import SensorMLPEncoder, SensorTransformerEncoder


def build_image_tensor(obs_dict, camera_names):
    return torch.stack(
        [
            obs_dict[DataKey.get_rgb_image_key(camera_name)]
            for camera_name in camera_names
        ],
        dim=1,
    )


def get_sensor_meta_info(model_meta_info):
    sensor_meta = model_meta_info.get("sensor")
    if sensor_meta is not None:
        return sensor_meta

    legacy_sensor_meta = model_meta_info.get("state", {})
    legacy_sensor_keys = list(legacy_sensor_meta.get("keys", []))
    if len(legacy_sensor_keys) == 0:
        return {"keys": [], "aug_std": 0.0, "per_key": {}}
    if not all(sensor_key in DataKey.MEASURED_DATA_KEYS for sensor_key in legacy_sensor_keys):
        return {"keys": [], "aug_std": 0.0, "per_key": {}}

    per_key = {}
    if len(legacy_sensor_keys) == 1:
        per_key[legacy_sensor_keys[0]] = dict(legacy_sensor_meta)

    return {
        "keys": legacy_sensor_keys,
        "aug_std": legacy_sensor_meta.get("aug_std", 0.0),
        "per_key": per_key,
        "legacy_flat": True,
        **{
            key: value
            for key, value in legacy_sensor_meta.items()
            if key not in {"keys", "aug_std"}
        },
    }


def _sensor_uses_per_key_metadata(sensor_meta_info):
    return len(sensor_meta_info.get("per_key", {})) > 0


def get_sensor_step_dim_from_sensor_meta(sensor_meta_info, sensor_key, data_meta_info=None):
    per_key_meta = sensor_meta_info.get("per_key", {})
    if sensor_key in per_key_meta:
        sensor_key_meta = per_key_meta[sensor_key]
        step_dim = sensor_key_meta.get("step_dim")
        if step_dim is not None:
            return int(step_dim)
        return _infer_sensor_step_dim(sensor_key_meta, data_meta_info)
    return _infer_sensor_step_dim(sensor_meta_info, data_meta_info)


def build_sensor_specs(sensor_meta_info, data_meta_info=None):
    sensor_keys = list(sensor_meta_info.get("keys", []))
    if len(sensor_keys) == 0:
        return OrderedDict(), "tensor"

    if _sensor_uses_per_key_metadata(sensor_meta_info):
        return (
            OrderedDict(
                (
                    sensor_key,
                    get_sensor_step_dim_from_sensor_meta(
                        sensor_meta_info,
                        sensor_key,
                        data_meta_info,
                    ),
                )
                for sensor_key in sensor_keys
            ),
            "dict",
        )

    return (
        OrderedDict(
            [
                (
                    "__legacy_sensor__",
                    _infer_sensor_step_dim(sensor_meta_info, data_meta_info),
                )
            ]
        ),
        "tensor",
    )


def _build_state_tensor(obs_dict, image_tensor, n_obs_steps):
    batch_size = image_tensor.shape[0]
    device = image_tensor.device
    dtype = image_tensor.dtype

    state = obs_dict.get("state")
    if state is None:
        state = torch.zeros((batch_size, n_obs_steps, 0), dtype=dtype, device=device)
    else:
        state = state.to(device=device, dtype=dtype)
        if state.ndim == 2:
            state = state[:, None, :]
        elif state.ndim != 3:
            raise ValueError(
                f"Expected state to have 2 or 3 dims, but got shape {tuple(state.shape)}."
            )

        if state.shape[1] == 1 and n_obs_steps > 1:
            state = state.expand(-1, n_obs_steps, -1)
        elif state.shape[1] != n_obs_steps:
            raise ValueError(
                f"Expected state history length {n_obs_steps}, but got {state.shape[1]}."
            )

    task_emb = obs_dict.get("task_emb")
    if task_emb is not None:
        task_emb = task_emb.to(device=device, dtype=dtype)
        if task_emb.ndim != 2:
            raise ValueError(
                "Expected task_emb to have shape (batch, dim), "
                f"but got {tuple(task_emb.shape)}."
            )
        task_emb = task_emb[:, None, :].expand(-1, n_obs_steps, -1)
        state = torch.cat((state, task_emb), dim=-1)

    return state


def _build_is_pad(action_mask):
    if action_mask.ndim == 3:
        return ~action_mask[..., 0].bool()
    if action_mask.ndim == 2:
        return ~action_mask.bool()
    raise ValueError(
        "Expected action_mask to have shape (batch, steps) or "
        f"(batch, steps, dim), but got {tuple(action_mask.shape)}."
    )


def _convert_resnet_feature_state_dict_for_token_backbone(state_dict):
    prefix_map = {
        "conv1": "0",
        "bn1": "1",
        "layer1": "4",
        "layer2": "5",
        "layer3": "6",
        "layer4": "7",
    }
    wrapper_prefixes = {"_model", "model", "module"}
    converted = {}
    for key, value in state_dict.items():
        key_parts = key.split(".")
        while len(key_parts) > 0 and key_parts[0] in wrapper_prefixes:
            key_parts = key_parts[1:]
        if len(key_parts) == 0:
            continue

        root_key = key_parts[0]
        if root_key in {"0", "1", "4", "5", "6", "7"}:
            converted[".".join(key_parts)] = value
            continue
        if root_key not in prefix_map:
            continue

        converted_key = prefix_map[root_key]
        if len(key_parts) > 1:
            converted_key += "." + ".".join(key_parts[1:])
        converted[converted_key] = value
    return converted


def _extract_prefixed_state_dict(state_dict, prefix):
    prefixed = {}
    prefix_with_dot = prefix + "."
    for key, value in state_dict.items():
        if key.startswith(prefix_with_dot):
            prefixed[key[len(prefix_with_dot) :]] = value
    return prefixed


def _load_feature_restore_bundle(restore_path):
    restored = torch.load(restore_path, map_location="cpu", weights_only=False)
    restore_meta_info = restored.get("model_meta_info")
    if restore_meta_info is None:
        meta_info_path = os.path.join(os.path.dirname(restore_path), "model_meta_info.pkl")
        if os.path.exists(meta_info_path):
            with open(meta_info_path, "rb") as f:
                restore_meta_info = pickle.load(f)
    return restored, restore_meta_info


def _infer_sensor_step_dim(sensor_meta_info, data_meta_info=None):
    data_meta_info = data_meta_info or {}

    sensor_step_dim = data_meta_info.get("sensor_step_dim")
    if sensor_step_dim is not None:
        return int(sensor_step_dim)

    for key in ("mean", "std", "min", "max", "range"):
        value = sensor_meta_info.get(key)
        if value is not None:
            value = np.asarray(value)
            if value.ndim >= 1:
                return int(value.shape[-1])

    example = sensor_meta_info.get("example")
    if example is None:
        return 0

    example = np.asarray(example)
    if example.ndim >= 2:
        return int(example.shape[-1])

    chunk_size = data_meta_info.get("chunk_size")
    if chunk_size is not None and chunk_size > 0 and example.size % chunk_size == 0:
        return int(example.size // chunk_size)

    return int(example.size)


def _validate_pretrained_feature_metadata(restore_meta_info):
    if restore_meta_info is None:
        return

    feature_backbone = restore_meta_info.get("policy", {}).get("feature_backbone")
    if feature_backbone is not None and feature_backbone != 18:
        raise ValueError(
            "FingertipSensorPolicy currently uses a ResNet-18 image backbone, "
            f"but feature_restore_path was pretrained with ResNet-{feature_backbone}. "
            "Use a ResNet-18 pretrain checkpoint."
        )


def load_feature_restore_metadata(restore_path):
    if not restore_path:
        return None
    _, restore_meta_info = _load_feature_restore_bundle(restore_path)
    _validate_pretrained_feature_metadata(restore_meta_info)
    return restore_meta_info


def load_feature_restore_path_into_fingertip_sensor_policy(policy, restore_path):
    if not restore_path:
        return

    restored, restore_meta_info = _load_feature_restore_bundle(restore_path)
    _validate_pretrained_feature_metadata(restore_meta_info)

    obs_tokenizer = policy.obs_tokenizer
    if hasattr(obs_tokenizer, "base_tokenizer"):
        obs_tokenizer = obs_tokenizer.base_tokenizer

    image_backbones = getattr(obs_tokenizer, "image_backbones", None)
    if image_backbones is None:
        raise ValueError("FingertipSensorPolicy image_backbones not found.")
    policy_camera_names = tuple(getattr(policy, "camera_names", ()))

    features_state = restored.get("features")
    exported_camera_names = tuple(
        restored.get(
            "export_camera_names",
            restore_meta_info.get("image", {}).get("camera_names", ())
            if restore_meta_info is not None
            else (),
        )
    )
    if isinstance(features_state, dict) and all(
        isinstance(value, dict) for value in features_state.values()
    ):
        if len(exported_camera_names) == 0:
            exported_camera_names = tuple(features_state.keys())
        missing_camera_names = [
            camera_name
            for camera_name in policy_camera_names
            if camera_name not in features_state
        ]
        if missing_camera_names:
            raise ValueError(
                "feature_restore_path is missing camera-specific features for "
                f"{missing_camera_names}."
            )
        for camera_name, backbone in zip(policy_camera_names, image_backbones):
            converted_state_dict = _convert_resnet_feature_state_dict_for_token_backbone(
                features_state[camera_name]
            )
            if len(converted_state_dict) == 0:
                sample_keys = list(features_state[camera_name].keys())[:10]
                raise ValueError(
                    "Failed to extract ResNet feature weights from "
                    f"restore_path={restore_path} for camera={camera_name}. "
                    f"Sample keys: {sample_keys}"
                )
            backbone.body.load_state_dict(converted_state_dict, strict=False)
        return

    if isinstance(features_state, dict):
        state_dict = features_state
    elif "model" in restored:
        state_dict = _extract_prefixed_state_dict(restored["model"], "features")
    else:
        state_dict = restored
    converted_state_dict = _convert_resnet_feature_state_dict_for_token_backbone(
        state_dict
    )
    if len(converted_state_dict) == 0:
        sample_keys = list(state_dict.keys())[:10]
        raise ValueError(
            "Failed to extract ResNet feature weights from "
            f"restore_path={restore_path}. Sample keys: {sample_keys}"
        )

    for backbone in image_backbones:
        backbone.body.load_state_dict(converted_state_dict, strict=False)


def _build_sensor_encoder_from_restore_metadata(restore_state_dict, restore_meta_info):
    if restore_meta_info is None:
        raise ValueError("Sensor encoder restore requires model_meta_info.")

    policy_meta = restore_meta_info["policy"]
    sensor_meta = get_sensor_meta_info(restore_meta_info)
    sensor_chunk_size = restore_meta_info["data"]["chunk_size"]
    sensor_encoder_type = policy_meta.get("sensor_encoder_type", "mlp")
    clip_dim = policy_meta["clip_dim"]

    def build_sensor_encoder(sensor_dim):
        if sensor_encoder_type == "mlp":
            return SensorMLPEncoder(
                sensor_chunk_size * sensor_dim,
                policy_meta["sensor_mlp_hidden_dim"],
                clip_dim,
            )
        if sensor_encoder_type == "transformer":
            return SensorTransformerEncoder(
                sensor_dim,
                policy_meta["sensor_transformer_dim"],
                policy_meta["sensor_transformer_num_heads"],
                policy_meta["sensor_transformer_num_layers"],
                clip_dim,
                dim_feedforward=policy_meta["sensor_transformer_dim_feedforward"],
                dropout=policy_meta["sensor_transformer_dropout"],
                max_seq_len=sensor_chunk_size,
            )
        raise ValueError(
            f"Unsupported sensor encoder type: "
            f"{sensor_encoder_type}"
        )

    sensor_keys = list(sensor_meta["keys"])
    if "sensor_encoders" in restore_state_dict:
        sensor_encoders = OrderedDict()
        for sensor_key in sensor_keys:
            if sensor_key not in restore_state_dict["sensor_encoders"]:
                raise ValueError(
                    "sensor_encoders in feature_restore_path are missing "
                    f"{sensor_key}."
                )
            sensor_dim = get_sensor_step_dim_from_sensor_meta(
                sensor_meta,
                sensor_key,
                restore_meta_info.get("data"),
            )
            sensor_encoder = build_sensor_encoder(sensor_dim)
            sensor_encoder.load_state_dict(
                restore_state_dict["sensor_encoders"][sensor_key]
            )
            sensor_encoders[sensor_key] = sensor_encoder
        return sensor_encoders, clip_dim, sensor_chunk_size, sensor_keys, "dict"

    if "sensor_encoder" in restore_state_dict:
        sensor_encoder_state_dict = restore_state_dict["sensor_encoder"]
    elif "model" in restore_state_dict:
        sensor_encoder_state_dict = _extract_prefixed_state_dict(
            restore_state_dict["model"], "sensor_encoder"
        )
    else:
        sensor_encoder_state_dict = {}
    if len(sensor_encoder_state_dict) == 0:
        raise ValueError("sensor encoder weights were not found in feature_restore_path.")

    sensor_dim = _infer_sensor_step_dim(sensor_meta, restore_meta_info.get("data"))
    sensor_encoder = build_sensor_encoder(sensor_dim)
    sensor_encoder.load_state_dict(sensor_encoder_state_dict)
    return (
        OrderedDict([("__legacy_sensor__", sensor_encoder)]),
        clip_dim,
        sensor_chunk_size,
        sensor_keys,
        "tensor",
    )


class PretrainedSensorConditioner(nn.Module):
    def __init__(self, sensor_encoders, sensor_output_dim, hidden_dim):
        super().__init__()
        self.sensor_keys = list(sensor_encoders.keys())
        self.sensor_encoders = nn.ModuleDict(sensor_encoders)
        self.sensor_token_projection = nn.ModuleDict(
            {
                sensor_key: nn.Linear(sensor_output_dim, hidden_dim)
                for sensor_key in self.sensor_keys
            }
        )

    def forward(self, sensor):
        if not isinstance(sensor, Mapping):
            if len(self.sensor_keys) != 1:
                raise ValueError(
                    "sensor must be a mapping when multiple sensor encoders are configured."
                )
            sensor = {self.sensor_keys[0]: sensor}

        sensor_tokens = []
        for sensor_key in self.sensor_keys:
            if sensor_key not in sensor:
                raise ValueError(f"sensor is missing key: {sensor_key}")
            sensor_embedding = self.sensor_encoders[sensor_key](sensor[sensor_key])
            sensor_tokens.append(
                self.sensor_token_projection[sensor_key](sensor_embedding).unsqueeze(1)
            )
        return torch.cat(sensor_tokens, dim=1)


def _build_sensor_encoder_from_policy_config(
    *,
    sensor_encoder_type,
    sensor_dim,
    sensor_chunk_size,
    hidden_dim,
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
            hidden_dim,
        )
    if sensor_encoder_type == "transformer":
        return SensorTransformerEncoder(
            sensor_dim,
            sensor_transformer_dim,
            sensor_transformer_num_heads,
            sensor_transformer_num_layers,
            hidden_dim,
            dim_feedforward=sensor_transformer_dim_feedforward,
            dropout=sensor_transformer_dropout,
            max_seq_len=sensor_chunk_size,
        )
    raise ValueError(
        f"Unsupported sensor_encoder_type for scratch training: {sensor_encoder_type}"
    )


class _ImageStateTokenizer(nn.Module):
    """Per observation step, emits one token per camera followed by one state token."""

    def __init__(self, state_dim, hidden_dim, n_cameras):
        super().__init__()
        self.image_backbones = nn.ModuleList(
            [ResNet18TokenBackbone(hidden_dim) for _ in range(n_cameras)]
        )
        self.state_proj = nn.Linear(state_dim, hidden_dim)

    def forward(self, state, image):
        """state: (B, T, S); image: (B, n_cameras, T, C, H, W)."""
        if state.dim() == 2:
            state = state[:, None, :]
        if image.dim() == 5:
            image = image[:, :, None]

        tokens = []
        for obs_step in range(image.shape[2]):
            for camera_idx, backbone in enumerate(self.image_backbones):
                tokens.append(backbone(image[:, camera_idx, obs_step]).unsqueeze(1))
            tokens.append(self.state_proj(state[:, obs_step]).unsqueeze(1))
        return torch.cat(tokens, dim=1)


class FingertipSensorObservationTokenizer(nn.Module):
    """Image/state tokens, optionally followed by one token per sensor modality."""

    def __init__(self, state_dim, hidden_dim, n_cameras):
        super().__init__()
        self.base_tokenizer = _ImageStateTokenizer(state_dim, hidden_dim, n_cameras)
        self.sensor_tokenizer = None

    def set_sensor_tokenizer(self, sensor_tokenizer):
        self.sensor_tokenizer = sensor_tokenizer

    def forward(self, state, image, sensor=None):
        tokens = self.base_tokenizer(state, image)
        if self.sensor_tokenizer is None:
            if sensor is not None:
                raise ValueError("sensor was provided, but sensor_tokenizer is not configured.")
            return tokens
        if sensor is None:
            raise ValueError("sensor_tokenizer is configured, but sensor input was not provided.")

        sensor_tokens = self.sensor_tokenizer(sensor)
        if sensor_tokens.ndim == 2:
            sensor_tokens = sensor_tokens.unsqueeze(1)
        return torch.cat((tokens, sensor_tokens), dim=1)


class FingertipSensorDiT(DiTDiffusionPolicy):
    def __init__(
        self,
        *,
        state_dim,
        action_dim,
        chunk_size,
        camera_names,
        hidden_dim=512,
        **dit_kwargs,
    ):
        super().__init__()
        self.camera_names = list(camera_names)
        self.obs_tokenizer = FingertipSensorObservationTokenizer(
            state_dim, hidden_dim, len(self.camera_names)
        )
        self.init_diffusion(
            action_dim=action_dim,
            chunk_size=chunk_size,
            hidden_dim=hidden_dim,
            **dit_kwargs,
        )

    def forward(self, state, image, actions=None, is_pad=None, sensor=None):
        obs_tokens = self.obs_tokenizer(state, image, sensor)
        if actions is None:
            return self.sample(obs_tokens)
        return self.diffusion_loss(
            obs_tokens, actions[:, : self.chunk_size], is_pad[:, : self.chunk_size]
        )


class FingertipSensorPolicyAdapter(nn.Module):
    def __init__(
        self,
        state_dim,
        task_emb_dim,
        action_dim,
        camera_names,
        n_obs_steps,
        n_action_steps,
        hidden_dim=512,
        dropout=0.1,
        num_blocks=6,
        nhead=8,
        dim_feedforward=2048,
        train_diffusion_steps=100,
        eval_diffusion_steps=8,
        feature_restore_path="",
        sensor_dim=0,
        sensor_chunk_size=0,
        sensor_specs=None,
        sensor_input_keys=None,
        sensor_input_mode="tensor",
        sensor_encoder_type="mlp",
        sensor_mlp_hidden_dim=256,
        sensor_transformer_dim=128,
        sensor_transformer_num_heads=8,
        sensor_transformer_num_layers=4,
        sensor_transformer_dropout=0.1,
        sensor_transformer_dim_feedforward=512,
    ):
        super().__init__()

        self.camera_names = list(camera_names)
        self.state_dim = state_dim
        self.task_emb_dim = task_emb_dim
        self.n_obs_steps = n_obs_steps
        self.sensor_specs = OrderedDict(sensor_specs or {})
        self.sensor_input_keys = list(sensor_input_keys or [])
        self.sensor_input_mode = sensor_input_mode

        # task_emb (if any) is concatenated to every state of the history.
        self.policy = FingertipSensorDiT(
            state_dim=state_dim + task_emb_dim,
            action_dim=action_dim,
            chunk_size=n_action_steps,
            camera_names=camera_names,
            hidden_dim=hidden_dim,
            num_blocks=num_blocks,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            train_diffusion_steps=train_diffusion_steps,
            eval_diffusion_steps=eval_diffusion_steps,
        )
        load_feature_restore_path_into_fingertip_sensor_policy(
            self.policy, feature_restore_path
        )

        self.pretrained_sensor_conditioner = None
        if sensor_dim > 0 and sensor_chunk_size > 0:
            if feature_restore_path:
                restored, restore_meta_info = _load_feature_restore_bundle(
                    feature_restore_path
                )
                (
                    sensor_encoders,
                    sensor_output_dim,
                    restored_chunk_size,
                    restored_sensor_keys,
                    restored_sensor_input_mode,
                ) = _build_sensor_encoder_from_restore_metadata(
                    restored, restore_meta_info
                )
                if self.sensor_input_keys and self.sensor_input_keys != restored_sensor_keys:
                    raise ValueError(
                        "sensor_keys in training meta info do not match feature_restore_path: "
                        f"{self.sensor_input_keys} != {restored_sensor_keys}."
                    )
                if self.sensor_input_mode != restored_sensor_input_mode:
                    raise ValueError(
                        "sensor input mode in training meta info does not match "
                        f"feature_restore_path: {self.sensor_input_mode} != {restored_sensor_input_mode}."
                    )
                if sensor_chunk_size != restored_chunk_size:
                    raise ValueError(
                        "sensor_chunk_size in training meta info does not match the "
                        f"pretrained sensor encoder chunk size: {sensor_chunk_size} != {restored_chunk_size}."
                    )
            else:
                sensor_output_dim = hidden_dim
                sensor_encoders = OrderedDict(
                    (
                        sensor_key,
                        _build_sensor_encoder_from_policy_config(
                            sensor_encoder_type=sensor_encoder_type,
                            sensor_dim=single_sensor_dim,
                            sensor_chunk_size=sensor_chunk_size,
                            hidden_dim=hidden_dim,
                            sensor_mlp_hidden_dim=sensor_mlp_hidden_dim,
                            sensor_transformer_dim=sensor_transformer_dim,
                            sensor_transformer_num_heads=sensor_transformer_num_heads,
                            sensor_transformer_num_layers=sensor_transformer_num_layers,
                            sensor_transformer_dropout=sensor_transformer_dropout,
                            sensor_transformer_dim_feedforward=sensor_transformer_dim_feedforward,
                        ),
                    )
                    for sensor_key, single_sensor_dim in self.sensor_specs.items()
                )

            self.pretrained_sensor_conditioner = PretrainedSensorConditioner(
                sensor_encoders=sensor_encoders,
                sensor_output_dim=sensor_output_dim,
                hidden_dim=hidden_dim,
            )
            self.policy.obs_tokenizer.set_sensor_tokenizer(
                self.pretrained_sensor_conditioner
            )

    def _prepare_sensor_input(self, sensor):
        if sensor is None:
            return None
        if self.sensor_input_mode == "dict":
            if not isinstance(sensor, Mapping):
                raise ValueError("Expected sensor input mapping for per-key sensor mode.")
            missing_keys = [
                sensor_key
                for sensor_key in self.sensor_input_keys
                if sensor_key not in sensor
            ]
            if missing_keys:
                raise ValueError(f"sensor is missing keys: {missing_keys}")
            return {sensor_key: sensor[sensor_key] for sensor_key in self.sensor_input_keys}
        if isinstance(sensor, Mapping):
            missing_keys = [
                sensor_key
                for sensor_key in self.sensor_input_keys
                if sensor_key not in sensor
            ]
            if missing_keys:
                raise ValueError(f"sensor is missing keys: {missing_keys}")
            return torch.cat(
                [sensor[sensor_key] for sensor_key in self.sensor_input_keys],
                dim=-1,
            )
        return sensor

    def _prepare_obs(self, obs_dict):
        image = build_image_tensor(obs_dict, self.camera_names)
        state = _build_state_tensor(obs_dict, image, self.n_obs_steps)
        sensor = self._prepare_sensor_input(obs_dict.get("sensor"))
        return state, image, sensor

    def compute_loss(self, batch):
        state, image, sensor = self._prepare_obs(batch["obs"])
        return self.policy(
            state,
            image,
            batch["action"],
            _build_is_pad(batch["action_mask"]),
            sensor=sensor,
        )

    def predict_action(self, obs_dict):
        state, image, sensor = self._prepare_obs(obs_dict)
        return {"action": self.policy(state, image, sensor=sensor)}


def build_fingertip_sensor_policy_from_meta_info(model_meta_info):
    policy_meta = model_meta_info["policy"]
    # Checkpoints from older versions may carry these removed options.
    if policy_meta.get("modal_policy_variant", "SensorContrastDP") != "SensorContrastDP":
        raise ValueError(
            f"modal_policy_variant={policy_meta['modal_policy_variant']} is no longer supported."
        )
    if policy_meta.get("task_emb_mode", "state_concat") != "state_concat":
        raise ValueError(f"task_emb_mode={policy_meta['task_emb_mode']} is no longer supported.")
    sensor_meta = get_sensor_meta_info(model_meta_info)
    sensor_keys = sensor_meta.get("keys", [])
    sensor_chunk_size = model_meta_info["data"].get("sensor_chunk_size", 0)
    sensor_specs, sensor_input_mode = build_sensor_specs(
        sensor_meta,
        model_meta_info.get("data"),
    )
    sensor_dim = (
        sum(sensor_specs.values()) if sensor_input_mode == "tensor" else len(sensor_specs)
    ) if len(sensor_keys) > 0 and sensor_chunk_size > 0 else 0
    return FingertipSensorPolicyAdapter(
        state_dim=len(model_meta_info["state"]["example"]),
        task_emb_dim=policy_meta.get("task_emb_dim", 0),
        action_dim=len(model_meta_info["action"]["example"]),
        camera_names=model_meta_info["image"]["camera_names"],
        n_obs_steps=model_meta_info["data"]["n_obs_steps"],
        n_action_steps=model_meta_info["data"]["n_action_steps"],
        hidden_dim=policy_meta["hidden_dim"],
        dropout=policy_meta["dropout"],
        num_blocks=policy_meta["num_blocks"],
        nhead=policy_meta["nhead"],
        dim_feedforward=policy_meta["dim_feedforward"],
        train_diffusion_steps=policy_meta["train_diffusion_steps"],
        eval_diffusion_steps=policy_meta["eval_diffusion_steps"],
        feature_restore_path=policy_meta.get("feature_restore_path", ""),
        sensor_dim=sensor_dim,
        sensor_chunk_size=sensor_chunk_size,
        sensor_specs=sensor_specs,
        sensor_input_keys=sensor_keys,
        sensor_input_mode=sensor_input_mode,
        sensor_encoder_type=policy_meta.get("sensor_encoder_type", "mlp"),
        sensor_mlp_hidden_dim=policy_meta.get("sensor_mlp_hidden_dim", 256),
        sensor_transformer_dim=policy_meta.get("sensor_transformer_dim", 128),
        sensor_transformer_num_heads=policy_meta.get(
            "sensor_transformer_num_heads", 8
        ),
        sensor_transformer_num_layers=policy_meta.get(
            "sensor_transformer_num_layers", 4
        ),
        sensor_transformer_dropout=policy_meta.get(
            "sensor_transformer_dropout", 0.1
        ),
        sensor_transformer_dim_feedforward=policy_meta.get(
            "sensor_transformer_dim_feedforward", 512
        ),
    )

