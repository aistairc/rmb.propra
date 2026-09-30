# UR5e + Fingertip Sensor Environment

`RealUR5eMultiSensorDemo` extends the `RealUR5eDemo` environment of
[RoboManipBaselines](https://github.com/isri-aist/RoboManipBaselines) (RMB) with
fingertip sensors streamed over ROS 2. RMB itself is not modified; the extra data
keys are registered by a compatibility patch
([`common/RmbCompat.py`](../common/RmbCompat.py)) applied by the entry points in `bin/`.

| Component | File |
| --- | --- |
| UR5e + fingertip sensor environment | [`real/ur5e/RealUR5eMultiSensorEnvBase.py`](real/ur5e/RealUR5eMultiSensorEnvBase.py) |
| Demo environment | [`real/ur5e/RealUR5eMultiSensorDemoEnv.py`](real/ur5e/RealUR5eMultiSensorDemoEnv.py) |
| Teleop / rollout operation | [`operation/OperationRealUR5eMultiSensorDemo.py`](operation/OperationRealUR5eMultiSensorDemo.py) |
| ROS 2 subscriber | [`../ros/FingerSensorSubscriber.py`](../ros/FingerSensorSubscriber.py) |
| Configuration | [`../configs/RealUR5eMultiSensorDemoEnv.yaml`](../configs/RealUR5eMultiSensorDemoEnv.yaml) |

## Fingertip sensors (ROS 2)

The sensor driver node is not part of this repository and must be running in a
separate process. Source the ROS 2 workspace that provides the message package
before launching Teleop / Rollout. The default configuration expects:

| Item | Value |
| --- | --- |
| Topics | `finger_sensor_1/force_and_distance`, `finger_sensor_2/force_and_distance` |
| Message type | `finger_sensor_ros_msgs/msg/ForceAndDistanceData` |
| Fields | `force` (tactile), `distance` (proximity) |

Topics, message type, and fields can be changed in the configuration file.

## Recorded data keys

| DataKey | Description |
| --- | --- |
| `measured_tactile_sensor` | Tactile values at each control step |
| `measured_proximity_sensor` | Proximity values at each control step |
| `measured_force_sensor` / `measured_sound_sensor` / `measured_torque_sensor` | Additional modalities (recorded when configured) |
| `measured_<modality>_sensor_chunk` | Latest high-rate samples in the ROS ring buffer at each control step |

When a `_chunk` key is available, the pretraining and policy datasets build each
sensor history from the high-rate chunks; otherwise they fall back to the
per-step values. Select the modalities with `--sensor_keys`, e.g.
`--sensor_keys measured_tactile_sensor measured_proximity_sensor`.

At rollout time, `--sensor_history_source ros_buffer` builds the sensor history
from the subscriber's high-rate ring buffer, matching training
(see [`policy/fingertip_sensor_policy/README.md`](../policy/fingertip_sensor_policy/README.md)).
