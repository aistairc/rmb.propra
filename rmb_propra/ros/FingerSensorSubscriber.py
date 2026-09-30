'''
[!TODO]
Fingertip sensor models and the corresponding ROS packages are not publicly available at this time.
'''

from __future__ import annotations

from collections import deque
import threading
import time
from typing import Any, Mapping, Sequence

import numpy as np


class FingerSensorSubscriber:
    def __init__(
        self,
        sensor_topics: Mapping[str, str],
        *,
        message_type: str = "finger_sensor_ros_msgs/msg/ForceAndDistanceData",
        field_names: Sequence[str] = ("force", "distance"),
        field_sizes: Mapping[str, int] | None = None,
        qos_depth: int = 10,
        spin_timeout_sec: float = 0.01,
        ring_buffer_size: int = 100, # you set this to 100~1000 as following pc specs. 
    ) -> None:
        if len(sensor_topics) == 0:
            raise ValueError(
                f"[{self.__class__.__name__}] sensor_topics must not be empty."
            )

        self.sensor_names = list(sensor_topics.keys())
        self.sensor_topics = dict(sensor_topics)
        self.message_type = message_type
        self.field_names = tuple(field_names)
        self.field_sizes = dict(field_sizes or {"force": 3, "distance": 6})
        self.qos_depth = int(qos_depth)
        self.spin_timeout_sec = float(spin_timeout_sec)
        self.ring_buffer_size = int(ring_buffer_size)
        if self.ring_buffer_size <= 0:
            raise ValueError(
                f"[{self.__class__.__name__}] ring_buffer_size must be positive."
            )
        self.single_sensor_dim = sum(
            self.field_sizes[field] for field in self.field_names
        )
        self.sensor_dim = self.single_sensor_dim * len(self.sensor_names)

        self._empty_event_template = {
            field_name: np.zeros(self.field_sizes[field_name], dtype=np.float64)
            for field_name in self.field_names
        }
        self._latest_events = {
            sensor_name: self._make_empty_event()
            for sensor_name in self.sensor_names
        }
        self._event_buffers = {
            sensor_name: deque(maxlen=self.ring_buffer_size)
            for sensor_name in self.sensor_names
        }
        self._field_ready = {
            sensor_name: {field_name: False for field_name in self.field_names}
            for sensor_name in self.sensor_names
        }
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._event_seq = 0

        self._rclpy, message_cls = self._resolve_ros_dependencies(message_type)
        self._owns_rclpy_context = not self._rclpy.ok()
        if self._owns_rclpy_context:
            self._rclpy.init(args=None)

        node_name = f"rmb_finger_sensor_subscriber_{int(time.time() * 1e6)}"
        self._node = self._rclpy.create_node(node_name)
        self._executor = self._rclpy.executors.SingleThreadedExecutor()
        self._executor.add_node(self._node)
        self._subscriptions = []

        for sensor_name, topic_name in self.sensor_topics.items():
            subscription = self._node.create_subscription(
                message_cls,
                topic_name,
                self._make_callback(sensor_name),
                self.qos_depth,
            )
            self._subscriptions.append(subscription)

        self._spin_thread = threading.Thread(target=self._spin, daemon=True)
        self._spin_thread.start()

    def _make_empty_event(self) -> dict[str, Any]:
        return {
            "seq": -1,
            "recv_time": np.nan,
            **{
                field_name: field_value.copy()
                for field_name, field_value in self._empty_event_template.items()
            },
        }

    def _resolve_ros_dependencies(self, message_type: str):
        try:
            import rclpy
            from rosidl_runtime_py.utilities import get_message
        except ImportError as exc:
            raise RuntimeError(
                f"[{self.__class__.__name__}] Failed to import ROS 2 Python modules."
            ) from exc

        try:
            message_cls = get_message(message_type)
        except (AttributeError, ModuleNotFoundError, ValueError) as exc:
            raise RuntimeError(
                f"[{self.__class__.__name__}] Failed to resolve ROS message type '{message_type}'. "
                "Source the ROS 2 workspace that contains this interface package before running Teleop or Rollout."
            ) from exc

        return rclpy, message_cls

    def _make_callback(self, sensor_name: str):
        def callback(message) -> None:
            event = {
                "seq": self._event_seq,
                "recv_time": time.monotonic(),
            }
            for field_name in self.field_names:
                event[field_name] = self._extract_field_value(message, field_name)

            with self._lock:
                event["seq"] = self._event_seq
                self._event_seq += 1
                self._latest_events[sensor_name] = event
                self._event_buffers[sensor_name].append(event)
                for field_name in self.field_names:
                    self._field_ready[sensor_name][field_name] = True

        return callback

    def _extract_field_value(self, message, field_name: str) -> np.ndarray:
        expected_size = self.field_sizes[field_name]
        field_value = np.asarray(getattr(message, field_name), dtype=np.float64).reshape(
            -1
        )
        if field_value.size < expected_size:
            padded = np.zeros(expected_size, dtype=np.float64)
            padded[: field_value.size] = field_value
            return padded
        if field_value.size > expected_size:
            return field_value[:expected_size]
        return field_value

    def _spin(self) -> None:
        while (not self._stop_event.is_set()) and self._rclpy.ok():
            self._executor.spin_once(timeout_sec=self.spin_timeout_sec)

    def wait_until_ready(self, timeout_sec: float) -> bool:
        end_time = time.monotonic() + timeout_sec
        while time.monotonic() < end_time:
            if self.is_ready():
                return True
            time.sleep(0.01)
        return self.is_ready()

    def is_ready(self) -> bool:
        with self._lock:
            return all(
                all(field_ready.values()) for field_ready in self._field_ready.values()
            )

    def get_state(self) -> np.ndarray:
        with self._lock:
            return np.concatenate(
                [
                    np.concatenate(
                        [
                            self._latest_events[sensor_name][field_name]
                            for field_name in self.field_names
                        ],
                        axis=0,
                    )
                    for sensor_name in self.sensor_names
                ],
                axis=0,
            ).astype(np.float64, copy=True)

    def get_single_sensor_state(self, sensor_name: str) -> np.ndarray:
        with self._lock:
            return np.concatenate(
                [
                    self._latest_events[sensor_name][field_name]
                    for field_name in self.field_names
                ],
                axis=0,
            ).astype(np.float64, copy=True)

    def get_state_dict(self) -> Mapping[str, np.ndarray]:
        with self._lock:
            return {
                field_name: np.concatenate(
                    [
                        self._latest_events[sensor_name][field_name]
                        for sensor_name in self.sensor_names
                    ],
                    axis=0,
                ).astype(np.float64, copy=True)
                for field_name in self.field_names
            }

    def get_latest_event(self, sensor_name: str) -> Mapping[str, Any]:
        with self._lock:
            return self._copy_event(self._latest_events[sensor_name])

    def get_latest_events(self) -> Mapping[str, Mapping[str, Any]]:
        with self._lock:
            return {
                sensor_name: self._copy_event(event)
                for sensor_name, event in self._latest_events.items()
            }

    def get_buffer_events(self, sensor_name: str) -> list[Mapping[str, Any]]:
        with self._lock:
            events = list(self._event_buffers[sensor_name])

        return [self._copy_event(event) for event in events]

    def get_events_since(self, sensor_name: str, last_seq: int | None = None) -> list[Mapping[str, Any]]:
        with self._lock:
            events = list(self._event_buffers[sensor_name])

        if last_seq is None:
            selected_events = events
        else:
            selected_events = [event for event in events if event["seq"] > last_seq]

        return [self._copy_event(event) for event in selected_events]

    def get_latest_event_seq(self, sensor_name: str) -> int:
        with self._lock:
            return int(self._latest_events[sensor_name]["seq"])

    def _copy_event(self, event: Mapping[str, Any]) -> dict[str, Any]:
        copied_event = {
            "seq": int(event["seq"]),
            "recv_time": float(event["recv_time"]),
        }
        for field_name in self.field_names:
            copied_event[field_name] = np.array(
                event[field_name], dtype=np.float64, copy=True
            )
        return copied_event

    def close(self) -> None:
        self._stop_event.set()
        if hasattr(self, "_spin_thread"):
            self._spin_thread.join(timeout=1.0)
        if hasattr(self, "_executor"):
            self._executor.shutdown()
        if hasattr(self, "_node"):
            self._node.destroy_node()
        if self._owns_rclpy_context and self._rclpy.ok():
            self._rclpy.shutdown()
