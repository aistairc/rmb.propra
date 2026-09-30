from __future__ import annotations

import warnings

import numpy as np
from gymnasium.spaces import Box, Dict

from robo_manip_baselines.envs.real.ur5e.RealUR5eEnvBase import RealUR5eEnvBase

from rmb_propra.common.RmbCompat import (
    MEASURED_FORCE_SENSOR,
    MEASURED_PROXIMITY_SENSOR,
    MEASURED_SOUND_SENSOR,
    MEASURED_TACTILE_SENSOR,
    MEASURED_TORQUE_SENSOR,
)
from rmb_propra.ros import FingerSensorSubscriber


class RealUR5eMultiSensorEnvBase(RealUR5eEnvBase):
    DEFAULT_FINGER_SENSOR_TOPICS = {
        "finger_sensor_1": "finger_sensor_1/force_and_distance",
        "finger_sensor_2": "finger_sensor_2/force_and_distance",
    }
    # Variable shapes of force and distance fields for chunk data saving
    FINGER_SENSOR_CHUNK_KEY = "measured_finger_sensor_chunk"
    TACTILE_SENSOR_CHUNK_KEY = "measured_tactile_sensor_chunk"
    PROXIMITY_SENSOR_CHUNK_KEY = "measured_proximity_sensor_chunk"
    FINGER_SENSOR_CHUNK_TIME_KEY = "measured_finger_sensor_chunk_time"
    FINGER_SENSOR_CHUNK_MASK_KEY = "measured_finger_sensor_chunk_mask"
    FINGER_SENSOR_CHUNK_SEQ_KEY = "measured_finger_sensor_chunk_seq"

    def __init__(
        self,
        *,
        finger_sensor_topics=None,
        finger_sensor_message_type="finger_sensor_ros_msgs/msg/ForceAndDistanceData",
        finger_sensor_fields=None,
        finger_sensor_field_sizes=None,
        finger_sensor_qos_depth=10,
        finger_sensor_ring_buffer_size=100,
        finger_sensor_save_chunk_size=100,
        finger_sensor_timeout_sec=2.0,
        finger_sensor_required=True,
        **kwargs,
    ):
        super().__init__(**kwargs)

        if finger_sensor_topics is None:
            finger_sensor_topics = self.DEFAULT_FINGER_SENSOR_TOPICS.copy()
        # The defaults are the original ForceAndDistanceData layout.  Additional
        # fields (force, sound, tactile, torque, ...) are opt-in via the config
        # and are propagated without a code change.
        if finger_sensor_fields is None:
            finger_sensor_fields = ("force", "distance")
        if finger_sensor_field_sizes is None:
            finger_sensor_field_sizes = {"force": 3, "distance": 6}
        missing_field_sizes = set(finger_sensor_fields) - set(finger_sensor_field_sizes)
        if missing_field_sizes:
            raise ValueError(
                "finger_sensor_field_sizes is missing entries for "
                f"{sorted(missing_field_sizes)}."
            )

        self.finger_sensor_subscriber = FingerSensorSubscriber(
            finger_sensor_topics,
            message_type=finger_sensor_message_type,
            field_names=finger_sensor_fields,
            field_sizes=finger_sensor_field_sizes,
            qos_depth=finger_sensor_qos_depth,
            ring_buffer_size=finger_sensor_ring_buffer_size,
        )
        self.finger_sensor_names = self.finger_sensor_subscriber.sensor_names
        self.finger_sensor_topics = dict(finger_sensor_topics)
        self.finger_sensor_fields = tuple(finger_sensor_fields)
        self.finger_sensor_field_sizes = dict(finger_sensor_field_sizes)
        self.finger_sensor_message_type = finger_sensor_message_type
        self.finger_sensor_ring_buffer_size = int(finger_sensor_ring_buffer_size)
        self.finger_sensor_save_chunk_size = int(finger_sensor_save_chunk_size)
        if self.finger_sensor_save_chunk_size <= 0:
            raise ValueError(
                f"[{self.__class__.__name__}] finger_sensor_save_chunk_size must be positive."
            )
        self.finger_sensor_dim = self.finger_sensor_subscriber.sensor_dim
        self.sensor_field_dims = {
            field_name: len(self.finger_sensor_names) * int(field_size)
            for field_name, field_size in self.finger_sensor_field_sizes.items()
        }
        self.tactile_sensor_dim = self.sensor_field_dims.get(
            "tactile", self.sensor_field_dims.get("force", 0)
        )
        self.proximity_sensor_dim = self.sensor_field_dims.get(
            "proximity", self.sensor_field_dims.get("distance", 0)
        )
        self.observation_space = Dict(
            {
                **self.observation_space.spaces,
                **{
                    f"{field_name}_sensor": Box(
                        low=-np.inf,
                        high=np.inf,
                        shape=(field_dim,),
                        dtype=np.float64,
                    )
                    for field_name, field_dim in self.sensor_field_dims.items()
                },
                # Legacy observation names remain available even when the
                # configured message uses force/distance rather than
                # tactile/proximity field names.
                "tactile_sensor": Box(
                    low=-np.inf,
                    high=np.inf,
                    shape=(self.tactile_sensor_dim,),
                    dtype=np.float64,
                ),
                "proximity_sensor": Box(
                    low=-np.inf,
                    high=np.inf,
                    shape=(self.proximity_sensor_dim,),
                    dtype=np.float64,
                ),
            }
        )

        is_finger_sensor_ready = self.finger_sensor_subscriber.wait_until_ready(
            finger_sensor_timeout_sec
        )
        if not is_finger_sensor_ready:
            message = (
                f"[{self.__class__.__name__}] Timed out waiting for finger sensor data "
                f"after {finger_sensor_timeout_sec:.1f}s. "
                f"topics={self.finger_sensor_topics}. "
                "Teleop will continue with zero-filled sensor values until messages arrive."
            )
            if finger_sensor_required:
                warnings.warn(message, RuntimeWarning, stacklevel=2)
            else:
                print(message)

    @property
    def measured_keys_to_save(self):
        measured_keys = [*super().measured_keys_to_save]
        if "tactile" in self.finger_sensor_fields or "force" in self.finger_sensor_fields:
            measured_keys.append(MEASURED_TACTILE_SENSOR)
        if "proximity" in self.finger_sensor_fields or "distance" in self.finger_sensor_fields:
            measured_keys.append(MEASURED_PROXIMITY_SENSOR)
        field_to_key = {
            "force": MEASURED_FORCE_SENSOR,
            "sound": MEASURED_SOUND_SENSOR,
            "tactile": MEASURED_TACTILE_SENSOR,
            "torque": MEASURED_TORQUE_SENSOR,
        }
        measured_keys.extend(
            key for field_name, key in field_to_key.items()
            if field_name in self.finger_sensor_fields and key not in measured_keys
        )
        return measured_keys

    def _get_obs(self):
        obs = super()._get_obs()
        finger_sensor_state = self.finger_sensor_subscriber.get_state_dict()
        for field_name, values in finger_sensor_state.items():
            obs[f"{field_name}_sensor"] = values
        obs["tactile_sensor"] = finger_sensor_state.get(
            "tactile", finger_sensor_state.get("force", np.zeros(self.tactile_sensor_dim))
        )
        obs["proximity_sensor"] = finger_sensor_state.get(
            "proximity", finger_sensor_state.get("distance", np.zeros(self.proximity_sensor_dim))
        )

        return obs

    def get_tactile_sensor_from_obs(self, obs):
        return obs["tactile_sensor"]

    def get_proximity_sensor_from_obs(self, obs):
        return obs["proximity_sensor"]

    def get_sensor_field_from_obs(self, obs, field_name):
        return obs[f"{field_name}_sensor"]

    def reset(self, *args, **kwargs):
        return super().reset(*args, **kwargs)

    def get_finger_sensor_chunk_to_save(self):
        chunk_data = {
            field_name: np.zeros(
                (len(self.finger_sensor_names), self.finger_sensor_save_chunk_size, field_size),
                dtype=np.float64,
            )
            for field_name, field_size in self.finger_sensor_field_sizes.items()
        }
        chunk_time = np.full(
            (len(self.finger_sensor_names), self.finger_sensor_save_chunk_size),
            np.nan,
            dtype=np.float64,
        )
        chunk_mask = np.zeros(
            (len(self.finger_sensor_names), self.finger_sensor_save_chunk_size),
            dtype=bool,
        )
        chunk_seq = np.full(
            (len(self.finger_sensor_names), self.finger_sensor_save_chunk_size),
            -1,
            dtype=np.int64,
        )

        for sensor_idx, sensor_name in enumerate(self.finger_sensor_names):
            events = self.finger_sensor_subscriber.get_buffer_events(sensor_name)
            if len(events) == 0:
                continue

            # Save the current ring buffer snapshot in chronological order.
            if len(events) > self.finger_sensor_save_chunk_size:
                events = events[-self.finger_sensor_save_chunk_size :]

            for event_idx, event in enumerate(events):
                for field_name in self.finger_sensor_fields:
                    chunk_data[field_name][sensor_idx, event_idx] = event[field_name]
                chunk_time[sensor_idx, event_idx] = event["recv_time"]
                chunk_mask[sensor_idx, event_idx] = True
                chunk_seq[sensor_idx, event_idx] = event["seq"]

        saved_chunks = {
            self.FINGER_SENSOR_CHUNK_TIME_KEY: chunk_time,
            self.FINGER_SENSOR_CHUNK_MASK_KEY: chunk_mask,
            self.FINGER_SENSOR_CHUNK_SEQ_KEY: chunk_seq,
        }
        # Preserve old dataset names.  The updated fields are saved using the
        # corresponding measured_<field>_sensor_chunk names.
        chunk_key_by_field = {
            "force": "measured_force_sensor_chunk",
            "sound": "measured_sound_sensor_chunk",
            "tactile": self.TACTILE_SENSOR_CHUNK_KEY,
            "torque": "measured_torque_sensor_chunk",
            "distance": self.PROXIMITY_SENSOR_CHUNK_KEY,
            "proximity": self.PROXIMITY_SENSOR_CHUNK_KEY,
        }
        for field_name, values in chunk_data.items():
            saved_chunks[chunk_key_by_field[field_name]] = values
        # Old force/distance-only recordings expect tactile/proximity chunks.
        if "force" in chunk_data:
            saved_chunks.setdefault(self.TACTILE_SENSOR_CHUNK_KEY, chunk_data["force"])
        if "distance" in chunk_data:
            saved_chunks.setdefault(self.PROXIMITY_SENSOR_CHUNK_KEY, chunk_data["distance"])
        return saved_chunks

    def close(self):
        if hasattr(self, "finger_sensor_subscriber"):
            self.finger_sensor_subscriber.close()
        super().close()
