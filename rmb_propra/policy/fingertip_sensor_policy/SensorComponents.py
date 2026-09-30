"""Sensor encoders and sensor-history loading shared by pretraining and training."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from robo_manip_baselines.common import DataKey, get_skipped_data_seq

from rmb_propra.common.RmbCompat import (
    MEASURED_FORCE_SENSOR,
    MEASURED_FORCE_SENSOR_CHUNK,
    MEASURED_FINGER_SENSOR_CHUNK_MASK,
    MEASURED_FINGER_SENSOR_CHUNK_SEQ,
    MEASURED_FINGER_SENSOR_CHUNK_TIME,
    MEASURED_PROXIMITY_SENSOR_CHUNK,
    MEASURED_SOUND_SENSOR,
    MEASURED_SOUND_SENSOR_CHUNK,
    MEASURED_TACTILE_SENSOR_CHUNK,
    MEASURED_TORQUE_SENSOR,
    MEASURED_TORQUE_SENSOR_CHUNK,
)


def get_sensor_chunk_key(sensor_key):
    return {
        MEASURED_FORCE_SENSOR: MEASURED_FORCE_SENSOR_CHUNK,
        MEASURED_SOUND_SENSOR: MEASURED_SOUND_SENSOR_CHUNK,
        DataKey.MEASURED_TACTILE_SENSOR: MEASURED_TACTILE_SENSOR_CHUNK,
        MEASURED_TORQUE_SENSOR: MEASURED_TORQUE_SENSOR_CHUNK,
        DataKey.MEASURED_PROXIMITY_SENSOR: MEASURED_PROXIMITY_SENSOR_CHUNK,
    }.get(sensor_key)


def _left_pad_sensor_history(history, target_len):
    if history.shape[0] >= target_len:
        return history[-target_len:]

    if history.shape[0] == 0:
        return np.zeros((target_len, history.shape[1]), dtype=np.float64)

    pad_len = target_len - history.shape[0]
    pad = np.repeat(history[:1], pad_len, axis=0)
    return np.concatenate([pad, history], axis=0)


def _extract_valid_sensor_chunk_history(
    chunk_values,
    *,
    chunk_size,
    chunk_mask=None,
    chunk_seq=None,
    chunk_time=None,
):
    # Scalar modalities such as sound are stored as
    # (num_sensors, saved_chunk_size) in the updated sample format.  Treat
    # their missing trailing feature axis as a single channel.
    if chunk_values.ndim == 2:
        chunk_values = chunk_values[..., np.newaxis]
    if chunk_values.ndim != 3:
        raise ValueError(
            "Expected chunk_values with shape "
            f"(num_sensors, saved_chunk_size, field_dim), got {chunk_values.shape}"
        )

    per_sensor_histories = []
    for sensor_idx in range(chunk_values.shape[0]):
        sensor_values = np.asarray(chunk_values[sensor_idx], dtype=np.float64)
        if chunk_mask is None:
            valid_mask = np.ones(sensor_values.shape[0], dtype=bool)
        else:
            valid_mask = np.asarray(chunk_mask[sensor_idx], dtype=bool)

        valid_indices = np.flatnonzero(valid_mask)
        if valid_indices.size == 0:
            sensor_history = np.zeros((0, sensor_values.shape[1]), dtype=np.float64)
        else:
            sensor_history = sensor_values[valid_indices]

            if chunk_seq is not None:
                order = np.argsort(
                    np.asarray(chunk_seq[sensor_idx])[valid_indices],
                    kind="stable",
                )
                sensor_history = sensor_history[order]
            elif chunk_time is not None:
                order = np.argsort(
                    np.asarray(chunk_time[sensor_idx], dtype=np.float64)[valid_indices],
                    kind="stable",
                )
                sensor_history = sensor_history[order]

        per_sensor_histories.append(
            _left_pad_sensor_history(sensor_history, chunk_size)
        )

    return np.concatenate(per_sensor_histories, axis=1)


def build_episode_key_sets(filenames):
    """Collect each episode's key set once, so __getitem__ never calls os.listdir()."""
    from robo_manip_baselines.common import RmbData

    key_sets = []
    for filename in filenames:
        with RmbData(filename) as rmb_data:
            key_sets.append(frozenset(rmb_data.keys()))
    return key_sets


def load_sensor_history_from_rmb_data(
    rmb_data, sensor_key, time_idx, skip, chunk_size, available_keys=None
):
    """Load the sensor history ending at time_idx.

    ``available_keys`` is the set of keys held by ``rmb_data``. Pass it to avoid
    ``key in rmb_data``, which rebuilds the key list via ``os.listdir()`` on the
    .rmb directory for every single check.
    """
    if available_keys is None:
        available_keys = rmb_data

    chunk_key = get_sensor_chunk_key(sensor_key)
    if chunk_key is not None and chunk_key in available_keys:
        chunk_values = get_skipped_data_seq(rmb_data[chunk_key][:], chunk_key, skip)[
            time_idx
        ]
        chunk_mask = None
        chunk_seq = None
        chunk_time = None

        if MEASURED_FINGER_SENSOR_CHUNK_MASK in available_keys:
            chunk_mask = get_skipped_data_seq(
                rmb_data[MEASURED_FINGER_SENSOR_CHUNK_MASK][:],
                MEASURED_FINGER_SENSOR_CHUNK_MASK,
                skip,
            )[time_idx]
        if MEASURED_FINGER_SENSOR_CHUNK_SEQ in available_keys:
            chunk_seq = get_skipped_data_seq(
                rmb_data[MEASURED_FINGER_SENSOR_CHUNK_SEQ][:],
                MEASURED_FINGER_SENSOR_CHUNK_SEQ,
                skip,
            )[time_idx]
        if MEASURED_FINGER_SENSOR_CHUNK_TIME in available_keys:
            chunk_time = get_skipped_data_seq(
                rmb_data[MEASURED_FINGER_SENSOR_CHUNK_TIME][:],
                MEASURED_FINGER_SENSOR_CHUNK_TIME,
                skip,
            )[time_idx]

        return _extract_valid_sensor_chunk_history(
            np.asarray(chunk_values, dtype=np.float64),
            chunk_size=chunk_size,
            chunk_mask=chunk_mask,
            chunk_seq=chunk_seq,
            chunk_time=chunk_time,
        )

    sensor_seq = get_skipped_data_seq(rmb_data[sensor_key][:], sensor_key, skip)
    episode_len = sensor_seq.shape[0]
    history_idxes = np.clip(
        np.arange(time_idx - chunk_size + 1, time_idx + 1),
        0,
        episode_len - 1,
    )
    return np.asarray(sensor_seq[history_idxes], dtype=np.float64)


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
        if x.ndim == 3:
            x = x.flatten(start_dim=1)
        return F.normalize(self.net(x), dim=-1)


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, embed_dim, max_len=512):
        super().__init__()

        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, embed_dim, 2, dtype=torch.float32)
            * (-np.log(10000.0) / embed_dim)
        )
        pe = torch.zeros(max_len, embed_dim, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x):
        seq_len = x.shape[1]
        if seq_len > self.pe.shape[1]:
            raise ValueError(
                f"Sequence length {seq_len} exceeds positional encoding capacity {self.pe.shape[1]}."
            )
        return x + self.pe[:, :seq_len]


class SensorTransformerEncoder(nn.Module):
    def __init__(
        self,
        input_dim,
        model_dim,
        num_heads,
        num_layers,
        output_dim,
        *,
        dim_feedforward,
        dropout,
        max_seq_len,
    ):
        super().__init__()
        self.input_norm = nn.LayerNorm(input_dim)
        self.input_projection = (
            nn.Identity()
            if input_dim == model_dim
            else nn.Linear(input_dim, model_dim)
        )
        self.positional_encoding = SinusoidalPositionalEncoding(
            model_dim, max_len=max_seq_len
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(model_dim),
        )
        self.output_projection = nn.Linear(model_dim, output_dim)

    def forward(self, x):
        if x.ndim != 3:
            raise ValueError(
                "SensorTransformerEncoder expects input with shape "
                f"(batch_size, seq_len, input_dim), got {x.shape}"
            )

        x = self.input_norm(x)
        x = self.input_projection(x)
        x = self.positional_encoding(x)
        encoded = self.transformer_encoder(x)
        pooled = encoded.mean(dim=1)
        return F.normalize(self.output_projection(pooled), dim=-1)
