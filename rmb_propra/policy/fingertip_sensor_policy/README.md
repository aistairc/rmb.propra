# Fingertip Sensor Policy

This module exposes `FingertipSensorPolicy`, the Stage-2 (action learning)
policy, for the RoboManipBaselines training and rollout interfaces.

The policy is a Transformer-based diffusion policy
(`rmb_propra/models/DiT.py`). Its conditioning tokens are, per
observation step, one ResNet-18 token per camera and one proprioceptive state
token, followed by one token per fingertip sensor modality (`--sensor_keys`).
The sensor encoders are restored from a Stage-1 pretraining checkpoint
(`--feature_restore_path`; PROPRA or the image-anchored baseline, see
[`pretrain/README.md`](../../pretrain/README.md)) and fine-tuned end-to-end, or
trained from scratch when no checkpoint is given. Without `--sensor_keys` it is
an image + state baseline.

| File | Contents |
|---|---|
| `FingertipSensorPolicy.py` | policy (tokenizer + DiT) and restoring pretrained encoders |
| `FingertipSensorPolicyDataset.py` | training dataset |
| `SensorComponents.py` | sensor encoders and sensor-history loading (shared with pretraining) |
| `TrainFingertipSensorPolicy.py` / `RolloutFingertipSensorPolicy.py` | RMB Train / Rollout entry points |

## Default hyperparameters (paper)

| Option | Default |
| --- | --- |
| `--num_epochs` / `--batch_size` | `1000` / `64` |
| `--train_diffusion_steps` / `--eval_diffusion_steps` | `100` / `8` |
| `--n_action_steps` (action horizon) | `16` |
| `--skip` | `5` |
| `--sensor_chunk_size` / `--sensor_encoder_type` | `50` / `transformer` (as in pretraining) |

The paper uses two cameras (e.g. `--camera_names front hand`).

## Train

Set `task_desc` in the dataset first:

```bash
python -m rmb_propra.misc.RefineRmbData /path/to/dataset \
  --task_desc "Pass the cable between the two pins."
```

```bash
python -m rmb_propra.bin.Train FingertipSensorPolicy \
  --dataset_dir /path/to/dataset \
  --checkpoint_dir /path/to/checkpoint
```

If you want to restore a pretrained encoder, pass the pretraining checkpoint
directly:

```bash
python -m rmb_propra.bin.Train FingertipSensorPolicy \
  --dataset_dir /path/to/dataset \
  --checkpoint_dir /path/to/checkpoint \
  --feature_restore_path /path/to/pretrain_checkpoint/pretrain_best.ckpt
```

If you also want to use the sensor encoder, specify `--sensor_keys`:

```bash
python -m rmb_propra.bin.Train FingertipSensorPolicy \
  --dataset_dir /path/to/dataset \
  --checkpoint_dir /path/to/checkpoint \
  --feature_restore_path /path/to/pretrain_checkpoint/pretrain_best.ckpt \
  --sensor_keys measured_tactile_sensor \
  --sensor_chunk_size 50
```

With `--language_conditioned`, the task-description embedding
(`sentence-transformers`) is concatenated to every state of the history.

## Rollout

```bash
python -m rmb_propra.bin.Rollout FingertipSensorPolicy MujocoUR5eCable \
  --checkpoint /path/to/checkpoint/policy_last.ckpt \
  --task_desc "Pass the cable between the two pins."
```

### Sensor history source at inference time

`--sensor_history_source` controls how the per-step sensor history fed to the
policy is assembled at rollout time. This only affects `tactile`/`proximity`
finger-sensor keys and only applies on real-robot environments that own a
`FingerSensorSubscriber`.

- `step` (default, backward-compatible): take the latest `obs["tactile_sensor"]`
  / `obs["proximity_sensor"]` once per policy step and slide a buffer of length
  `sensor_chunk_size`. Effective rate equals the policy control rate.
- `ros_buffer`: pull the most recent `sensor_chunk_size` valid samples from the
  ROS ring buffer (`FingerSensorSubscriber.get_buffer_events`) every step and
  reuse the same `_extract_valid_sensor_chunk_history` helper as the training
  data pipeline. This matches the high-frequency history seen during pretrain /
  train, at the cost of requiring the env to expose `finger_sensor_subscriber`
  and per-key sensor meta info (legacy single-sensor checkpoints are rejected).

```bash
python -m rmb_propra.bin.Rollout FingertipSensorPolicy RealUR5eMultiSensorDemo \
  --checkpoint /path/to/checkpoint/policy_last.ckpt \
  --task_desc "Pass the cable between the two pins." \
  --sensor_history_source ros_buffer
```

Make sure `FingerSensorSubscriber.ring_buffer_size` is at least
`sensor_chunk_size`; if fewer events are available the helper left-pads with the
oldest sample, matching training-time behavior.
