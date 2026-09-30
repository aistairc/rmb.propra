<div>

# Self-Supervised Anchoring of Fingertip Sensing to Proprioception and Proactive Actions for Robot Imitation Learning

[Tomohiro Motoda](https://scholar.google.com/citations?user=5MO4rRUAAAAJ)<sup>1</sup>, Masaki Murooka<sup>2</sup>, Keisuke Shirai<sup>1</sup>, Hanbit Oh<sup>1</sup>, Ryoichi Nakajo<sup>1</sup>, Shotaro Miwa<sup>1</sup>, Hugo Duarte<sup>1</sup>, Roman Mykhailyshyn<sup>1</sup>, and Yukiyasu Domae<sup>1</sup>

<sup>1</sup>National Institute of Advanced Industrial Science and Technology (AIST), Japan &nbsp;
<sup>2</sup>CNRS-AIST Joint Robotics Laboratory (JRL), Japan

[![arXiv](https://img.shields.io/badge/arXiv-2609.29822-b31b1b?style=flat-square&logo=arxiv)](https://arxiv.org/abs/2609.29822) [![Project Page](https://img.shields.io/badge/Project-Page-2ea44f?style=flat-square)](https://tomohiromotoda.github.io/nia.propra/) <!-- ![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white) 
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![ROS 2](https://img.shields.io/badge/ROS_2-Humble-22314E?style=flat-square&logo=ros&logoColor=white)-->

</div>

**PROPRA** (**PRO**prioceptive-and-**PR**oactive **A**nchoring) pretrains fingertip tactile and proximity encoders by aligning each sensor history, independently, with an anchor built from the robot's current proprioceptive state and its upcoming action chunk. Unlike image-anchored pretraining, the anchor is available at every step of manipulation, so proximity (informative before contact) and tactile (informative after contact) can each be aligned during their informative phases. The pretrained sensor encoders are then transferred to a Transformer-based diffusion policy; the anchor is used only for pretraining. Please refer to the project page: [https://tomohiromotoda.github.io/nia.propra/](https://tomohiromotoda.github.io/nia.propra/). 

## Installation

This code builds on [RoboManipBaselines](https://github.com/isri-aist/RoboManipBaselines) (RMB).

```bash
# 1. Install RoboManipBaselines (see its README)
# 2. Install this package
git clone https://github.com/TomohiroMOTODA/RMB_MultiSensorGripper.git
cd RMB_MultiSensorGripper
pip install -e .
# Optional: language-conditioned policies (--language_conditioned, DiTBlockPolicy)
pip install -e ".[language]"
```

Real-robot data collection and rollout use a UR5e with fingertip sensors streamed
over ROS 2; see [`envs/README.md`](rmb_propra/envs/README.md).

## Usage

### 1. Data collection

```bash
python -m rmb_propra.bin.Teleop RealUR5eMultiSensorDemo \
  --config rmb_propra/configs/RealUR5eMultiSensorDemoEnv.yaml
```

Demonstrations are saved in the RMB format together with the fingertip sensor
streams (`measured_tactile_sensor`, `measured_proximity_sensor`, ...).

> [!CAUTION] Fingertip sensor models and the corresponding ROS packages are not publicly available at this time.

### 2. Pretraining (PROPRA)

```bash
python -m rmb_propra.bin.Pretrain \
  @rmb_propra/configs/pretrain/Propra.args \
  --dataset_dir /path/to/dataset \
  --checkpoint_dir /path/to/pretrain_propra
```

| Config | Method |
| --- | --- |
| [`Propra.args`](rmb_propra/configs/pretrain/Propra.args) | PROPRA |
| [`ImageAnchor.args`](rmb_propra/configs/pretrain/ImageAnchor.args) | Image-anchored baseline |
| [`PropraWithImageAnchor.args`](rmb_propra/configs/pretrain/PropraWithImageAnchor.args) / [`PropraSigmoid.args`](rmb_propra/configs/pretrain/PropraSigmoid.args) / [`ImageAnchorSigmoid.args`](rmb_propra/configs/pretrain/ImageAnchorSigmoid.args) / [`SensorPairOnly.args`](rmb_propra/configs/pretrain/SensorPairOnly.args) | Additional variants |

Default hyperparameters follow the paper.

All options are described in [`pretrain/README.md`](rmb_propra/pretrain/README.md).

### 3. Policy training

The pretrained sensor encoders are restored and fine-tuned end-to-end with the policy.

```bash
python -m rmb_propra.bin.Train FingertipSensorPolicy \
  --dataset_dir /path/to/dataset \
  --checkpoint_dir /path/to/policy \
  --feature_restore_path /path/to/pretrain_propra/pretrain_best.ckpt \
  --sensor_keys measured_tactile_sensor measured_proximity_sensor
```

Omit `--feature_restore_path` to train the sensor encoders from scratch, or
`--sensor_keys` for a policy without fingertip sensors (images + proprioception).
See [`policy/fingertip_sensor_policy/README.md`](rmb_propra/policy/fingertip_sensor_policy/README.md).

### 4. Rollout

```bash
python -m rmb_propra.bin.Rollout FingertipSensorPolicy RealUR5eMultiSensorDemo \
  --checkpoint /path/to/policy/policy_last.ckpt \
  --config rmb_propra/configs/RealUR5eMultiSensorDemoEnv.yaml
```

The standard RMB policies (`Mlp`, `Act`, `DiffusionPolicy`, ...) can be used with
the same entry points.

## Repository structure

```
rmb_propra/
├── bin/        # Teleop / Pretrain / Train / Rollout entry points
├── pretrain/   # PROPRA and image-anchored pretraining
├── policy/
│   ├── fingertip_sensor_policy/  # diffusion policy with fingertip sensor tokens
│   └── dit_block_policy/         # language-conditioned DiT baseline
├── models/     # DiT blocks and ResNet image encoders
├── envs/       # UR5e + fingertip sensor environment
├── ros/        # ROS 2 fingertip sensor subscriber
├── configs/    # environment and pretraining configs
└── misc/       # data utilities (task description, format conversion, visualization)
```

## Citation

```bibtex
@misc{motoda2026propra,
  title={Self-Supervised Anchoring of Fingertip Sensing to Proprioception and Proactive Actions for Robot Imitation Learning},
  author={Tomohiro Motoda and Masaki Murooka and Keisuke Shirai and Hanbit Oh and Ryoichi Nakajo and Shotaro Miwa and Roman Mykhailyshyn and Hugo Duarte and Yukiyasu Domae},
  year={2026},
  eprint={2609.29822},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2609.29822},
}
```

## Acknowledgements

This code builds on [RoboManipBaselines](https://github.com/isri-aist/RoboManipBaselines). The DiT blocks in [`models/DiT.py`](rmb_propra/models/DiT.py) are ported from [dit-policy](https://github.com/SudeepDasari/dit-policy) (MIT License; see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)).
