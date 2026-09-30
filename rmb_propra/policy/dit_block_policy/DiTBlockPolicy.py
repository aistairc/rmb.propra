import copy

import torch
import torch.nn as nn

from robo_manip_baselines.common import DataKey

from ...models.DiT import DiTDiffusionPolicy
from ...models.ImageEncoder import ResNetTokenizer


class DiTBlockAgent(DiTDiffusionPolicy):
    """DiT diffusion policy conditioned on per-camera ResNet tokens + one obs token.

    Token layout follows dit-policy's ``DiffusionTransformerAgent``:
    ``[cam0_t0, ..., cam0_tN, cam1_t0, ..., obs]``.
    """

    def __init__(
        self,
        features,
        obs_dim,
        n_cams,
        action_dim,
        chunk_size,
        hidden_dim=512,
        dropout=0.1,
        **dit_kwargs,
    ):
        super().__init__()
        self.visual_features = nn.ModuleList(
            [features] + [copy.deepcopy(features) for _ in range(1, n_cams)]
        )
        embed_dim = features.embed_dim
        self._obs_proc = (
            nn.Sequential(nn.Dropout(p=0.2), nn.Linear(obs_dim, embed_dim))
            if obs_dim > 0
            else None
        )
        linear_proj = (
            nn.Identity() if hidden_dim == embed_dim else nn.Linear(embed_dim, hidden_dim)
        )
        self.post_proc = nn.Sequential(linear_proj, nn.Identity(), nn.Dropout(dropout))

        self.init_diffusion(
            action_dim=action_dim,
            chunk_size=chunk_size,
            hidden_dim=hidden_dim,
            dropout=dropout,
            **dit_kwargs,
        )

    def tokenize(self, camera_images, obs):
        """camera_images: list of (B, T, C, H, W); obs: (B, obs_dim)."""
        tokens = []
        for net, images in zip(self.visual_features, camera_images):
            batch_size, n_steps = images.shape[:2]
            embeds = net(images.reshape(batch_size * n_steps, *images.shape[2:]))
            tokens.append(embeds.reshape(batch_size, -1, net.embed_dim))
        if self._obs_proc is not None:
            tokens.append(self._obs_proc(obs)[:, None])
        return self.post_proc(torch.cat(tokens, dim=1))


class DiTBlockPolicyAdapter(nn.Module):
    def __init__(
        self,
        state_dim,
        task_emb_dim,
        action_dim,
        camera_names,
        n_obs_steps,
        n_action_steps,
        feature_backbone=18,
        feature_norm="group_norm",
        feature_num_groups=16,
        feature_weights="IMAGENET1K_V1",
        feature_restore_path="",
        dropout=0.1,
        hidden_dim=512,
        num_blocks=6,
        nhead=8,
        dim_feedforward=2048,
        train_diffusion_steps=100,
        eval_diffusion_steps=8,
    ):
        super().__init__()

        self.camera_names = list(camera_names)
        self.state_dim = state_dim
        self.task_emb_dim = task_emb_dim
        self.action_dim = action_dim
        self.n_obs_steps = n_obs_steps
        self.n_action_steps = n_action_steps

        tokenizer = ResNetTokenizer(
            size=feature_backbone,
            norm_name=feature_norm,
            num_groups=feature_num_groups,
            weights=feature_weights,
            restore_path=feature_restore_path,
        )
        self.agent = DiTBlockAgent(
            features=tokenizer,
            obs_dim=state_dim + task_emb_dim,
            n_cams=len(self.camera_names),
            action_dim=action_dim,
            chunk_size=n_action_steps,
            hidden_dim=hidden_dim,
            dropout=dropout,
            num_blocks=num_blocks,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            train_diffusion_steps=train_diffusion_steps,
            eval_diffusion_steps=eval_diffusion_steps,
        )

    def _tokenize(self, obs_dict):
        camera_images = [
            obs_dict[DataKey.get_rgb_image_key(camera_name)]
            for camera_name in self.camera_names
        ]
        obs_parts = []
        if self.state_dim > 0:
            obs_parts.append(obs_dict["state"])
        if self.task_emb_dim > 0:
            obs_parts.append(obs_dict["task_emb"])
        obs = torch.cat(obs_parts, dim=-1) if obs_parts else None
        return self.agent.tokenize(camera_images, obs)

    def compute_loss(self, batch):
        is_pad = ~batch["action_mask"][..., 0].bool()
        return self.agent.diffusion_loss(self._tokenize(batch["obs"]), batch["action"], is_pad)

    def predict_action(self, obs_dict, n_steps=None):
        return {"action": self.agent.sample(self._tokenize(obs_dict), n_steps=n_steps)}


def build_dit_block_policy_from_meta_info(model_meta_info):
    policy_meta = model_meta_info["policy"]
    return DiTBlockPolicyAdapter(
        state_dim=len(model_meta_info["state"]["example"]),
        task_emb_dim=policy_meta.get("task_emb_dim", 0),
        action_dim=len(model_meta_info["action"]["example"]),
        camera_names=model_meta_info["image"]["camera_names"],
        n_obs_steps=model_meta_info["data"]["n_obs_steps"],
        n_action_steps=model_meta_info["data"]["n_action_steps"],
        feature_backbone=policy_meta["feature_backbone"],
        feature_norm=policy_meta["feature_norm"],
        feature_num_groups=policy_meta["feature_num_groups"],
        feature_weights=policy_meta["feature_weights"],
        feature_restore_path=policy_meta["feature_restore_path"],
        dropout=policy_meta["dropout"],
        hidden_dim=policy_meta["hidden_dim"],
        num_blocks=policy_meta["num_blocks"],
        nhead=policy_meta["nhead"],
        dim_feedforward=policy_meta["dim_feedforward"],
        train_diffusion_steps=policy_meta["train_diffusion_steps"],
        eval_diffusion_steps=policy_meta["eval_diffusion_steps"],
    )
