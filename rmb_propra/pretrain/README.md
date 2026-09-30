# PROPRA Pretraining

Pretraining of the fingertip sensor encoders, as described in
[PROPRA (arXiv:2609.29822)](https://arxiv.org/abs/2609.29822).

- **PROPRA** (`Pretrain Propra`): each sensor history is aligned *independently*
  with an anchor built from proprioception and the upcoming (proactive) action
  chunk. Sensor modalities are not paired with each other; they are related only
  through the shared anchor.
- **Image anchor** (`Pretrain ImageAnchor`): baseline that aligns each sensor
  history with the camera image of the same time step.

Both write `pretrain_best.ckpt` / `pretrain_last.ckpt` in the same format.
`Train FingertipSensorPolicy --feature_restore_path` restores only the sensor
encoders (and the image backbone) from it; the anchor encoder, projection heads,
and logit scale/bias are used only for pretraining. At inference the policy needs
only images, proprioception, and sensor histories.

## Files

| File | Contents |
| --- | --- |
| `PretrainPropra.py` | PROPRA (extends `PretrainImageAnchor` with the anchor, its loss, and contact sampling) |
| `PretrainImageAnchor.py` | image-anchored pretraining; shared dataset, encoders, and losses |
| `AnchorInput.py` | anchor input assembly (`AnchorComponents`, contact flag, approach signal) |
| `ContactSampling.py` | contact/transition-prioritized sampling with cross-episode hard negatives |
| `RunPretrainDemo.py` | smoke test on random tensors (shapes, loss decrease, checkpoint restore) |

The sensor encoders (`SensorMLPEncoder` / `SensorTransformerEncoder`) are defined in
[`policy/fingertip_sensor_policy/SensorComponents.py`](../policy/fingertip_sensor_policy/SensorComponents.py)
and shared with the policy.

## Objective

```
L = anchor_loss_weight             * mean_m pair(z_anchor, z_m)      # anchor <-> sensor
  + image_anchor_weight            * mean_{c,m} pair(z_img_c, z_m)   # image <-> sensor (auxiliary)
  + sensor_pair_contrastive_weight * pair(z_tac, z_prox)             # sensor <-> sensor (ablation)
```

- `pair` is the symmetric InfoNCE loss with a learnable temperature initialized
  to 0.07 (`--init_logit_scale`, default log(1/0.07)), as in the paper.
  `--contrastive_loss_type sigmoid_pairwise` switches to a pairwise sigmoid loss
  (with a learnable bias, `--init_logit_bias`).
- PROPRA uses the anchor term only (`image_anchor_weight` and
  `sensor_pair_contrastive_weight` default to 0); the tactile and proximity
  losses are computed independently against the same anchor and averaged.
- `ImageAnchor` corresponds to the image term alone.

## Anchor

```
anchor_input = concat([
    proprio,          # --proprio_keys (default: measured_eef_pose + measured_gripper_joint_pos)
    action_chunk,     # --action_keys  (default: command_joint_pos + command_gripper_joint_pos), length --action_horizon
    contact_flag,     # optional (--anchor_contact): tactile magnitude > threshold (0/1)
    approach_signal,  # optional (--anchor_approach): -d(distance)/dt of the proximity signal
])
```

- As in the paper, the default anchor is the current proprioception and the next
  `--action_horizon 10` actions (about 1.67 s with `--skip 5` at 30 Hz control).
  The contact / approach components are optional extras.
- `--anchor_encoder_type mlp` (default) encodes the flat vector with `SensorMLPEncoder`;
  `transformer` tokenizes the action chunk with `SensorTransformerEncoder` and
  broadcasts the other components onto every token (requires the action component).
- The output is projected to `clip_dim` and L2-normalized, like the image and sensor embeddings.

## Options of `Pretrain Propra`

| Option | Description | Default |
| --- | --- | --- |
| `--anchor_loss_weight` | weight of the anchor <-> sensor loss | `1.0` |
| `--image_anchor_weight` | weight of the auxiliary image <-> sensor loss (0 skips image encoding) | `0.0` |
| `--sensor_pair_contrastive_weight` | weight of the direct sensor <-> sensor loss | `0.0` |
| `--contrastive_loss_type` | `infonce` / `sigmoid_pairwise` | `infonce` |
| `--anchor_proprio` `--anchor_action` / `--anchor_contact` `--anchor_approach` | enable each anchor component | on / off |
| `--anchor_encoder_type` | `mlp` / `transformer` | `mlp` |
| `--anchor_mlp_hidden_dim` | hidden size of the anchor MLP | `256` |
| `--proprio_keys` / `--action_keys` | data keys of the proprio / action components | see above |
| `--action_horizon` | action chunk length in skip-steps | `10` |
| `--contact_source_key` | data key of the contact flag | `measured_tactile_sensor` |
| `--contact_flag_threshold` / `--contact_flag_percentile` | contact threshold (from the percentile if unset) | `None` / `75` |
| `--distance_key` / `--distance_dims` | proximity key and channels (all if unset) | `measured_proximity_sensor` / `None` |
| `--approach_window` | finite-difference window of the approach signal (skip-steps) | `5` |
| `--contact_sampling` | prioritize contact/transition steps (`--no-contact_sampling` for uniform) | on |
| `--d_th` / `--d_th_percentile` | distance threshold of the contact mask (from the percentile if unset) | `None` / `20` |
| `--contact_sample_weight` | sampling weight of contact/transition steps | `4.0` |
| `--hard_negative_ratio` | fraction of each batch drawn from other episodes' contact steps | `0.25` |

Options shared with `Pretrain ImageAnchor` (defaults follow the paper):

| Option | Description | Default |
| --- | --- | --- |
| `--chunk_size` | sensor history length L (samples of the 100 Hz stream) | `50` (0.5 s) |
| `--skip` | control-step subsampling | `5` |
| `--sensor_encoder_type` | `transformer` (pre-norm, sinusoidal PE, mean pooling) / `mlp` | `transformer` |
| `--sensor_transformer_dim` / `--sensor_transformer_num_layers` | model width / depth of the sensor encoder | `128` / `4` |
| `--clip_dim` | embedding size | `512` |
| `--batch_size` / `--num_epochs` | | `512` / `1000` |
| `--lr` / `--weight_decay` | AdamW | `1e-4` / `1e-6` |

Other options: `--sensor_keys`, `--camera_names`, `--feature_backbone`, `--freeze_vision`, ...

## Configurations

| Config (`configs/pretrain/`) | Setting |
| --- | --- |
| `Propra.args` | PROPRA (paper) |
| `ImageAnchor.args` | image-anchored baseline (paper) |
| `PropraWithImageAnchor.args` | PROPRA + auxiliary image anchor (weight 0.3) |
| `PropraSigmoid.args` / `ImageAnchorSigmoid.args` | pairwise sigmoid loss instead of InfoNCE |
| `SensorPairOnly.args` | direct sensor <-> sensor loss only |

```bash
python -m rmb_propra.bin.Pretrain \
  @rmb_propra/configs/pretrain/Propra.args \
  --dataset_dir /path/to/dataset \
  --checkpoint_dir /path/to/pretrain_propra
```

The first line of an `.args` file is the method name (`Propra` / `ImageAnchor`);
options given after it on the command line override the file.

`Pretrain ImageAnchor` additionally supports `--pretrain_loss contrastive_loss
feature_regression_loss` (MSE distillation from image to sensor embeddings).

Checkpoints can also be used to resume pretraining.

## Policy training

```bash
python -m rmb_propra.bin.Train FingertipSensorPolicy \
  --dataset_dir /path/to/dataset \
  --checkpoint_dir /path/to/policy \
  --feature_restore_path /path/to/pretrain_propra/pretrain_best.ckpt \
  --sensor_keys measured_tactile_sensor measured_proximity_sensor
```

`--sensor_keys` (order) and the history length must match the pretraining run.

## Sanity check

```bash
# Runs every configuration on random tensors (CPU, a few minutes)
python -m rmb_propra.pretrain.RunPretrainDemo
python -m rmb_propra.pretrain.RunPretrainDemo --configs Propra,ImageAnchor --anchor_encoder_type transformer
```
