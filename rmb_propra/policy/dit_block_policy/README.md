# DiT Block Policy

A language-conditioned diffusion policy built on the DiT blocks of
[dit-policy](https://github.com/SudeepDasari/dit-policy)
(ported to `rmb_propra/models/DiT.py`), exposed through the
RoboManipBaselines training and rollout interfaces.

Each camera image history is encoded by its own torchvision ResNet (one token
per frame), and the current state concatenated with the task-description
embedding forms one additional token. Training requires `sentence-transformers`.

## Train

Set `task_desc` in the dataset first:

```bash
python -m rmb_propra.misc.RefineRmbData /path/to/dataset \
  --task_desc "Pass the cable between the two pins."
```

```bash
python -m rmb_propra.bin.Train DiTBlockPolicy \
  --dataset_dir /path/to/dataset \
  --checkpoint_dir /path/to/checkpoint
```

## Pretrain

```bash
python -m rmb_propra.bin.Pretrain DiTBlockPolicy \
  --dataset_dir /path/to/dataset \
  --checkpoint_dir /path/to/pretrain_checkpoint \
  --camera_names front hand \
  --sensor_keys measured_tactile_sensor measured_proximity_sensor
```

The exported `feature_best.ckpt` or `feature_last.ckpt` can be passed to
`Train DiTBlockPolicy` through `--feature_restore_path`.

## Rollout

```bash
python -m rmb_propra.bin.Rollout DiTBlockPolicy MujocoUR5eCable \
  --checkpoint /path/to/checkpoint/policy_last.ckpt \
  --task_desc "Pass the cable between the two pins."
```

## Reference

```bibtex
@article{dasari2024ditpi,
    title={The Ingredients for Robotic Diffusion Transformers},
    author = {Sudeep Dasari and Oier Mees and Sebastian Zhao and Mohan Kumar Srirama and Sergey Levine},
    journal = {arXiv preprint arXiv:2410.10088},
    year={2024},
}
```
