import argparse
import sys
import tempfile
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .AnchorInput import AnchorComponents
from .PretrainImageAnchor import ImageAnchorPretrainModel
from .PretrainPropra import PretrainPropra, PropraPretrainModel

# Keys follow configs/pretrain/<name>.args.
# (anchor_loss_weight, image_anchor_weight, sensor_pair_weight, contrastive_loss_type)
CONFIG_WEIGHTS = {
    "ImageAnchor": (0.0, 1.0, 0.0, "infonce"),
    "ImageAnchorSigmoid": (0.0, 1.0, 0.0, "sigmoid_pairwise"),
    "PropraSigmoid": (1.0, 0.0, 0.0, "sigmoid_pairwise"),
    "Propra": (1.0, 0.0, 0.0, "infonce"),
    "PropraWithImageAnchor": (1.0, 0.3, 0.0, "infonce"),
    "SensorPairOnly": (0.0, 0.0, 1.0, "infonce"),
}
ALL_CONFIGS = list(CONFIG_WEIGHTS)

DEMO = SimpleNamespace(
    clip_dim=64,
    chunk_size=20,
    sensor_dims=OrderedDict(
        [("measured_tactile_sensor", 6), ("measured_proximity_sensor", 6)]
    ),
    camera_names=["front"],
    image_size=64,
    proprio_dim=8,
    action_dim=8,
    action_horizon=5,
    num_samples=128,
    latent_dim=12,
)


def make_model(anchor_encoder_type):
    return PropraPretrainModel(
        anchor_components=AnchorComponents(),
        anchor_proprio_dim=DEMO.proprio_dim,
        anchor_action_dim=DEMO.action_dim,
        anchor_action_horizon=DEMO.action_horizon,
        anchor_encoder_type=anchor_encoder_type,
        anchor_mlp_hidden_dim=64,
        camera_names=DEMO.camera_names,
        sensor_dims=DEMO.sensor_dims,
        sensor_chunk_size=DEMO.chunk_size,
        clip_dim=DEMO.clip_dim,
        sensor_encoder_type="mlp",
        sensor_mlp_hidden_dim=64,
        sensor_transformer_dim=32,
        sensor_transformer_num_heads=4,
        sensor_transformer_num_layers=1,
        sensor_transformer_dropout=0.1,
        sensor_transformer_dim_feedforward=64,
        feature_backbone=18,
        feature_norm="group_norm",
        feature_num_groups=16,
        feature_weights="",  # no download in the demo
        feature_restore_path="",
        freeze_vision=False,
        init_logit_scale=float(np.log(10.0)),
        init_logit_bias=-10.0,
    )


def make_dummy_batches(batch_size, seed):
    """Correlated random batches: all modalities derive from a shared latent."""
    generator = torch.Generator().manual_seed(seed)
    num = DEMO.num_samples

    def randn(*shape):
        return torch.randn(*shape, generator=generator)

    latents = randn(num, DEMO.latent_dim)

    def project(out_dim):
        return latents @ randn(DEMO.latent_dim, out_dim)

    sensor = {
        key: project(dim).unsqueeze(1).expand(-1, DEMO.chunk_size, -1)
        + 0.1 * randn(num, DEMO.chunk_size, dim)
        for key, dim in DEMO.sensor_dims.items()
    }
    images = torch.nn.functional.interpolate(
        project(3 * 8 * 8).view(num, 3, 8, 8),
        size=DEMO.image_size,
        mode="bilinear",
    ).unsqueeze(1)  # [num, n_cameras=1, 3, H, W]

    data = {
        "sensor": sensor,
        "images": images,
        "proprio": project(DEMO.proprio_dim),
        "action_chunk": project(DEMO.action_horizon * DEMO.action_dim).view(
            num, DEMO.action_horizon, DEMO.action_dim
        ),
        "contact_flag": (randn(num, 1) > 0.5).float(),
        "approach_signal": randn(num, 1),
    }

    def slice_tree(value, start, end):
        if isinstance(value, dict):
            return {key: slice_tree(item, start, end) for key, item in value.items()}
        return value[start:end]

    return [
        slice_tree(data, start, start + batch_size)
        for start in range(0, num, batch_size)
    ]


def make_pretrain_stub(config, model, loss_type):
    """PretrainPropra carrying only what compute_loss needs."""
    anchor_w, img_w, pair_w, _ = CONFIG_WEIGHTS[config]
    pretrain = object.__new__(PretrainPropra)
    pretrain.model = model
    pretrain.args = SimpleNamespace(
        anchor_loss_weight=anchor_w,
        image_anchor_weight=img_w,
        sensor_pair_contrastive_weight=pair_w,
        contrastive_loss_type=loss_type,
    )
    return pretrain


def check_train_checkpoint_compat(model, tmp_dir):
    """Restore the exported bundle into the unchanged parent model."""
    bundle = model.export_feature_checkpoint()
    bundle["export_camera_names"] = DEMO.camera_names
    path = Path(tmp_dir) / "pretrain_demo.ckpt"
    torch.save(bundle, path)

    restored = ImageAnchorPretrainModel(
        camera_names=DEMO.camera_names,
        sensor_dims=DEMO.sensor_dims,
        sensor_chunk_size=DEMO.chunk_size,
        clip_dim=DEMO.clip_dim,
        sensor_encoder_type="mlp",
        sensor_mlp_hidden_dim=64,
        sensor_transformer_dim=32,
        sensor_transformer_num_heads=4,
        sensor_transformer_num_layers=1,
        sensor_transformer_dropout=0.1,
        sensor_transformer_dim_feedforward=64,
        feature_backbone=18,
        feature_norm="group_norm",
        feature_num_groups=16,
        feature_weights="",
        feature_restore_path=str(path),  # the exact path Train exercises
        freeze_vision=False,
        init_logit_scale=float(np.log(10.0)),
        init_logit_bias=-10.0,
    )
    for sensor_key in DEMO.sensor_dims:
        for restored_param, param in zip(
            restored.sensor_encoders[sensor_key].parameters(),
            model.sensor_encoders[sensor_key].parameters(),
        ):
            assert torch.equal(restored_param, param), (
                f"sensor encoder '{sensor_key}' did not restore identically"
            )


def run_config(config, args):
    torch.manual_seed(args.seed)
    _, _, _, loss_type = CONFIG_WEIGHTS[config]
    model = make_model(args.anchor_encoder_type)
    pretrain = make_pretrain_stub(config, model, loss_type)
    batches = make_dummy_batches(args.batch_size, args.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    epoch_losses = []
    for _ in range(args.epochs):
        losses = []
        for batch in batches:
            loss, _ = pretrain.compute_loss(batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        epoch_losses.append(float(np.mean(losses)))

    with tempfile.TemporaryDirectory() as tmp_dir:
        check_train_checkpoint_compat(model, tmp_dir)

    first, last = epoch_losses[0], epoch_losses[-1]
    decreased = last < first
    print(
        f"[RunPretrainDemo] {config:21s} loss {first:.4f} -> {last:.4f} "
        f"({'OK: decreased' if decreased else 'NG: did not decrease'}, "
        f"Train-ckpt restore OK)"
    )
    return decreased


def main(argv=None):
    parser = argparse.ArgumentParser(description="Smoke test for Stage-1 pretraining on random tensors.")
    parser.add_argument(
        "--configs",
        type=str,
        default="all",
        help=f"comma-separated subset of {ALL_CONFIGS} or 'all'",
    )
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--anchor_encoder_type", type=str, default="mlp", choices=["mlp", "transformer"]
    )
    args = parser.parse_args(argv)

    names = (
        ALL_CONFIGS
        if args.configs == "all"
        else [name.strip() for name in args.configs.split(",")]
    )
    results = {}
    for name in names:
        if name not in CONFIG_WEIGHTS:
            raise ValueError(f"unknown config {name!r}; choose from {ALL_CONFIGS}")
        results[name] = run_config(name, args)

    print("\n[RunPretrainDemo] summary:")
    for name, ok in results.items():
        print(f"  {name:21s} {'PASS' if ok else 'FAIL'}")
    if not all(results.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
