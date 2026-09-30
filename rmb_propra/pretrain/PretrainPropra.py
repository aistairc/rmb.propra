"""Main integration for our PROPRA

Each fingertip sensor history is aligned *independently* with a common anchor
built from proprioception and near-future (proactive) actions::
Configurations (configs/pretrain/*.args):

========================  ======================================================
config                    command
========================  ======================================================
Propra                    ``Pretrain Propra``  (paper: anchor only, symmetric InfoNCE)
ImageAnchor               ``Pretrain ImageAnchor``  (paper baseline)
PropraWithImageAnchor     ``Pretrain Propra --image_anchor_weight 0.3``
PropraSigmoid             ``Pretrain Propra --contrastive_loss_type sigmoid_pairwise``
ImageAnchorSigmoid        ``Pretrain ImageAnchor --contrastive_loss_type sigmoid_pairwise``
SensorPairOnly            ``Pretrain Propra --anchor_loss_weight 0
                          --sensor_pair_contrastive_weight 1.0``
========================  ======================================================
"""

import argparse
import sys
from collections import OrderedDict

import numpy as np
import torch
from torch.utils.data import DataLoader

from robo_manip_baselines.common import DataKey, RmbData, get_skipped_data_seq
from robo_manip_baselines.common.utils.DataUtils import normalize_data

from ..policy.fingertip_sensor_policy.SensorComponents import (
    SensorMLPEncoder,
    SensorTransformerEncoder,
)
from .AnchorInput import AnchorComponents, auto_contact_threshold, build_anchor_input
from .ContactSampling import build_sampler, HardNegativeBatchSampler
from .PretrainImageAnchor import (
    CONTRASTIVE_LOSS_ALIASES,
    PretrainImageAnchor,
    PretrainImageAnchorDataset,
    ImageAnchorPretrainModel,
    _pair_infonce_loss,
    _pair_sigmoid_pairwise_loss,
    compute_multi_sensor_infonce_loss,
    compute_multi_sensor_sigmoid_pairwise_loss,
    compute_sensor_pair_infonce_loss,
    compute_sensor_pair_sigmoid_pairwise_loss,
)


class PretrainPropraDataset(PretrainImageAnchorDataset):
    """Parent samples (images + sensor histories) plus the anchor components.

    Extra keys per sample: ``proprio`` [P], ``action_chunk`` [H, A],
    ``contact_flag`` [1], ``approach_signal`` [1]. Everything is computed at
    the same skip resolution as the parent's time index.
    """

    def __getitem__(self, index):
        data = super().__getitem__(index)
        anchor_meta = self.model_meta_info["anchor"]
        skip = self.model_meta_info["data"]["skip"]
        episode_idx, time_idx = self._resolve_global_index(index)

        with RmbData(self.filenames[episode_idx], self.enable_rmb_cache) as rmb_data:
            proprio = np.concatenate(
                [
                    get_skipped_data_seq(rmb_data[key][:], key, skip)[time_idx]
                    for key in anchor_meta["proprio_keys"]
                ]
            )

            horizon = anchor_meta["action_horizon"]
            action_parts = []
            for key in anchor_meta["action_keys"]:
                seq = get_skipped_data_seq(rmb_data[key][:], key, skip)
                # Right-pad with the final frame beyond the episode end.
                idxes = np.clip(np.arange(time_idx, time_idx + horizon), 0, seq.shape[0] - 1)
                action_parts.append(seq[idxes])
            action_chunk = np.concatenate(action_parts, axis=1)

            contact_seq = get_skipped_data_seq(
                rmb_data[anchor_meta["contact_source_key"]][:],
                anchor_meta["contact_source_key"],
                skip,
            )
            contact_flag = float(
                np.abs(contact_seq[time_idx]).mean() > anchor_meta["contact_threshold"]
            )

            distance_seq = get_skipped_data_seq(
                rmb_data[anchor_meta["distance_key"]][:], anchor_meta["distance_key"], skip
            )
            if anchor_meta["distance_dims"] is not None:
                distance_seq = distance_seq[:, anchor_meta["distance_dims"]]
            distance_seq = distance_seq.mean(axis=1)
            window = min(anchor_meta["approach_window"], time_idx)
            if window <= 0:
                approach = 0.0
            else:
                # Approach speed in skip-steps: positive while the distance shrinks.
                approach = float(
                    -(distance_seq[time_idx] - distance_seq[time_idx - window]) / window
                )
            approach /= anchor_meta["approach_std"]

        proprio = normalize_data(proprio, anchor_meta["proprio_stats"])
        action_chunk = normalize_data(action_chunk, anchor_meta["action_stats"])

        data["proprio"] = torch.tensor(proprio, dtype=torch.float32)
        data["action_chunk"] = torch.tensor(action_chunk, dtype=torch.float32)
        data["contact_flag"] = torch.tensor([contact_flag], dtype=torch.float32)
        data["approach_signal"] = torch.tensor([approach], dtype=torch.float32)
        return data


class PropraPretrainModel(ImageAnchorPretrainModel):
    """Parent model (vision/sensor encoders unchanged) plus one anchor encoder.

    The anchor encoder reuses the existing encoder classes:
    ``mlp`` -> ``SensorMLPEncoder`` on the flat anchor vector;
    ``transformer`` -> ``SensorTransformerEncoder`` over the action chunk,
    with proprio / contact / approach broadcast onto every action token
    (requires the action component). Both L2-normalize into ``clip_dim``, so
    anchor embeddings live on the same sphere as image/sensor embeddings.
    """

    def __init__(
        self,
        *,
        anchor_components,
        anchor_proprio_dim,
        anchor_action_dim,
        anchor_action_horizon,
        anchor_encoder_type,
        anchor_mlp_hidden_dim,
        **parent_kwargs,
    ):
        super().__init__(**parent_kwargs)
        self.anchor_components = anchor_components
        self.anchor_encoder_type = anchor_encoder_type
        self.anchor_action_horizon = anchor_action_horizon
        clip_dim = parent_kwargs["clip_dim"]

        if anchor_encoder_type == "mlp":
            self.anchor_encoder = SensorMLPEncoder(
                anchor_components.input_dim(anchor_proprio_dim, anchor_action_dim, anchor_action_horizon),
                anchor_mlp_hidden_dim,
                clip_dim,
            )
        elif anchor_encoder_type == "transformer":
            if not anchor_components.action:
                raise ValueError(
                    "anchor_encoder_type=transformer tokenizes the action chunk and "
                    "requires the action anchor component; use mlp instead"
                )
            token_dim = anchor_action_dim
            if anchor_components.proprio:
                token_dim += anchor_proprio_dim
            if anchor_components.contact:
                token_dim += 1
            if anchor_components.approach:
                token_dim += 1
            self.anchor_encoder = SensorTransformerEncoder(
                token_dim,
                parent_kwargs["sensor_transformer_dim"],
                parent_kwargs["sensor_transformer_num_heads"],
                parent_kwargs["sensor_transformer_num_layers"],
                clip_dim,
                dim_feedforward=parent_kwargs["sensor_transformer_dim_feedforward"],
                dropout=parent_kwargs["sensor_transformer_dropout"],
                max_seq_len=anchor_action_horizon,
            )
        else:
            raise ValueError(f"Unsupported anchor encoder type: {anchor_encoder_type}")

    def encode_anchor(self, batch):
        components = self.anchor_components
        if self.anchor_encoder_type == "mlp":
            anchor_input = build_anchor_input(
                proprio=batch.get("proprio"),
                action_chunk=batch.get("action_chunk"),
                contact_flag=batch.get("contact_flag"),
                approach_signal=batch.get("approach_signal"),
                components=components,
            )
            return self.anchor_encoder(anchor_input)

        tokens = [batch["action_chunk"]]  # [B, H, A]
        horizon = batch["action_chunk"].shape[1]

        def broadcast(value):
            return value.unsqueeze(1).expand(-1, horizon, -1)

        if components.proprio:
            tokens.append(broadcast(batch["proprio"]))
        if components.contact:
            tokens.append(broadcast(batch["contact_flag"]))
        if components.approach:
            tokens.append(broadcast(batch["approach_signal"]))
        return self.anchor_encoder(torch.cat(tokens, dim=-1))


class PretrainPropra(PretrainImageAnchor):
    DatasetClass = PretrainPropraDataset

    # ------------------------------------------------------------------ args
    def setup_args(self):
        anchor_parser = argparse.ArgumentParser(add_help=False)
        anchor_parser.add_argument(
            "--anchor_loss_weight",
            type=float,
            default=1.0,
            help="weight of the anchor<->sensor contrastive loss (lambda_anchor)",
        )
        anchor_parser.add_argument(
            "--image_anchor_weight",
            type=float,
            default=0.0,
            help=(
                "weight of the auxiliary image<->sensor contrastive loss "
                "(lambda_img); 0 disables the image anchor entirely"
            ),
        )
        anchor_parser.add_argument(
            "--anchor_encoder_type",
            type=str,
            default="mlp",
            choices=["mlp", "transformer"],
            help="anchor encoder architecture (reuses the existing encoder classes)",
        )
        anchor_parser.add_argument(
            "--anchor_mlp_hidden_dim",
            type=int,
            default=256,
            help="hidden dim of the anchor MLP encoder",
        )
        # The paper's anchor is the current proprioception plus the upcoming
        # action chunk; the contact / approach signals are optional extras.
        for component, default in (
            ("proprio", True),
            ("action", True),
            ("contact", False),
            ("approach", False),
        ):
            anchor_parser.add_argument(
                f"--anchor_{component}",
                action=argparse.BooleanOptionalAction,
                default=default,
                help=f"include the {component} component in the anchor input",
            )
        anchor_parser.add_argument(
            "--proprio_keys",
            type=str,
            nargs="+",
            default=[DataKey.MEASURED_EEF_POSE, DataKey.MEASURED_GRIPPER_JOINT_POS],
            help="data keys concatenated as the proprio anchor component",
        )
        anchor_parser.add_argument(
            "--action_keys",
            type=str,
            nargs="+",
            default=[DataKey.COMMAND_JOINT_POS, DataKey.COMMAND_GRIPPER_JOINT_POS],
            help="data keys concatenated as the near-future action chunk",
        )
        anchor_parser.add_argument(
            "--action_horizon",
            type=int,
            default=10,
            help="action chunk length in skip-steps (choose ~1 s of control)",
        )
        anchor_parser.add_argument(
            "--contact_source_key",
            type=str,
            default=DataKey.MEASURED_TACTILE_SENSOR,
            help="data key whose magnitude defines the contact flag",
        )
        anchor_parser.add_argument(
            "--contact_flag_threshold",
            type=float,
            default=None,
            help="contact threshold on mean |tactile|; None derives it from data",
        )
        anchor_parser.add_argument(
            "--contact_flag_percentile",
            type=float,
            default=75.0,
            help="percentile used when contact_flag_threshold is None",
        )
        anchor_parser.add_argument(
            "--distance_key",
            type=str,
            default=DataKey.MEASURED_PROXIMITY_SENSOR,
            help="data key providing the fingertip distance signal",
        )
        anchor_parser.add_argument(
            "--distance_dims",
            type=int,
            nargs="*",
            default=None,
            help="channel indices of distance_key holding distances (None -> all)",
        )
        anchor_parser.add_argument(
            "--approach_window",
            type=int,
            default=5,
            help="finite-difference window (skip-steps) of the approach signal",
        )
        anchor_parser.add_argument(
            "--contact_sampling",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="prioritize contact/transition steps in the train dataloader",
        )
        anchor_parser.add_argument(
            "--d_th",
            type=float,
            default=None,
            help="distance threshold of the contact mask; None derives it from data",
        )
        anchor_parser.add_argument(
            "--d_th_percentile",
            type=float,
            default=20.0,
            help="lower distance percentile used when d_th is None",
        )
        anchor_parser.add_argument(
            "--contact_sample_weight",
            type=float,
            default=4.0,
            help="sampling weight multiplier of contact/transition steps",
        )
        anchor_parser.add_argument(
            "--hard_negative_ratio",
            type=float,
            default=0.25,
            help="fraction of each batch drawn from other episodes' contact steps",
        )
        anchor_args, remaining_argv = anchor_parser.parse_known_args(sys.argv[1:])
        sys.argv = [sys.argv[0]] + remaining_argv
        super().setup_args()
        for key, value in vars(anchor_args).items():
            setattr(self.args, key, value)

        self.anchor_components = AnchorComponents(
            proprio=self.args.anchor_proprio,
            action=self.args.anchor_action,
            contact=self.args.anchor_contact,
            approach=self.args.anchor_approach,
        )
        if self.args.anchor_loss_weight < 0.0 or self.args.image_anchor_weight < 0.0:
            raise ValueError(
                f"[{self.__class__.__name__}] loss weights must be non-negative."
            )
        # The sensor-pair term needs two modalities, so with a single sensor key
        # it contributes nothing and the total loss would be empty.
        effective_sensor_pair_weight = (
            self.args.sensor_pair_contrastive_weight
            if len(self.args.sensor_keys) >= 2
            else 0.0
        )
        if (
            self.args.anchor_loss_weight == 0.0
            and self.args.image_anchor_weight == 0.0
            and effective_sensor_pair_weight == 0.0
        ):
            raise ValueError(
                f"[{self.__class__.__name__}] all loss terms are disabled; enable at "
                "least one of anchor_loss_weight / image_anchor_weight / "
                "sensor_pair_contrastive_weight (the latter additionally requires "
                f"two or more sensor keys, got {len(self.args.sensor_keys)})."
            )
        if self.args.anchor_loss_weight > 0.0 and not self.anchor_components.any():
            raise ValueError(
                f"[{self.__class__.__name__}] anchor loss requires at least one enabled "
                "anchor component."
            )
        if self.args.pretrain_loss != ["contrastive_loss"]:
            raise ValueError(
                f"[{self.__class__.__name__}] only contrastive_loss is supported; "
                "feature_regression_loss is not defined for the anchor objective."
            )
        if self.args.action_horizon <= 0:
            raise ValueError(f"[{self.__class__.__name__}] action_horizon must be positive.")

    # ------------------------------------------------------ meta information
    def setup_model_meta_info(self):
        super().setup_model_meta_info()

        proprio_list, action_list = [], []
        contact_mag_list, distance_list, approach_list = [], [], []
        # Per-file step signals cached for the contact-prioritized sampler.
        self._anchor_step_cache = {}
        for filename in self.all_filenames:
            with RmbData(filename) as rmb_data:
                proprio_list.append(
                    np.concatenate(
                        [
                            get_skipped_data_seq(rmb_data[key][:], key, self.args.skip)
                            for key in self.args.proprio_keys
                        ],
                        axis=1,
                    )
                )
                action_list.append(
                    np.concatenate(
                        [
                            get_skipped_data_seq(rmb_data[key][:], key, self.args.skip)
                            for key in self.args.action_keys
                        ],
                        axis=1,
                    )
                )
                contact_mag = np.abs(
                    get_skipped_data_seq(
                        rmb_data[self.args.contact_source_key][:],
                        self.args.contact_source_key,
                        self.args.skip,
                    )
                ).mean(axis=1)
                distance_seq = get_skipped_data_seq(
                    rmb_data[self.args.distance_key][:],
                    self.args.distance_key,
                    self.args.skip,
                )
                if self.args.distance_dims is not None:
                    distance_seq = distance_seq[:, self.args.distance_dims]
                distance_seq = distance_seq.mean(axis=1)

                contact_mag_list.append(contact_mag)
                distance_list.append(distance_seq)
                window = max(1, self.args.approach_window)
                approach_list.append(
                    -(distance_seq[window:] - distance_seq[:-window]) / window
                )
                self._anchor_step_cache[filename] = (distance_seq, contact_mag)

        contact_threshold = self.args.contact_flag_threshold
        if contact_threshold is None:
            contact_threshold = auto_contact_threshold(
                np.concatenate(contact_mag_list), self.args.contact_flag_percentile
            )
        d_th = self.args.d_th
        if d_th is None:
            d_th = float(
                np.percentile(np.concatenate(distance_list), self.args.d_th_percentile)
            )
        approach_all = np.concatenate(approach_list)
        approach_std = float(np.clip(approach_all.std(), 1e-6, None))

        proprio_stats = self.calc_stats_from_seq(np.concatenate(proprio_list, axis=0))
        action_stats = self.calc_stats_from_seq(np.concatenate(action_list, axis=0))

        self.model_meta_info["anchor"] = {
            "proprio_keys": list(self.args.proprio_keys),
            "action_keys": list(self.args.action_keys),
            "action_horizon": self.args.action_horizon,
            "proprio_dim": int(proprio_stats["mean"].shape[0]),
            "action_dim": int(action_stats["mean"].shape[0]),
            "proprio_stats": proprio_stats,
            "action_stats": action_stats,
            "components": {
                name: getattr(self.anchor_components, name)
                for name in ("proprio", "action", "contact", "approach")
            },
            "contact_source_key": self.args.contact_source_key,
            "contact_threshold": float(contact_threshold),
            "distance_key": self.args.distance_key,
            "distance_dims": self.args.distance_dims,
            "approach_window": self.args.approach_window,
            "approach_std": approach_std,
            "d_th": float(d_th),
            "anchor_encoder_type": self.args.anchor_encoder_type,
            "anchor_mlp_hidden_dim": self.args.anchor_mlp_hidden_dim,
            "anchor_loss_weight": self.args.anchor_loss_weight,
            "image_anchor_weight": self.args.image_anchor_weight,
        }

    # ---------------------------------------------------------------- model
    def setup_model(self):
        anchor_meta = self.model_meta_info["anchor"]
        self.model = PropraPretrainModel(
            anchor_components=self.anchor_components,
            anchor_proprio_dim=anchor_meta["proprio_dim"],
            anchor_action_dim=anchor_meta["action_dim"],
            anchor_action_horizon=anchor_meta["action_horizon"],
            anchor_encoder_type=self.args.anchor_encoder_type,
            anchor_mlp_hidden_dim=self.args.anchor_mlp_hidden_dim,
            camera_names=self.args.camera_names,
            sensor_dims=OrderedDict(
                (
                    sensor_key,
                    int(self.model_meta_info["sensor"]["per_key"][sensor_key]["step_dim"]),
                )
                for sensor_key in self.model_meta_info["sensor"]["keys"]
            ),
            sensor_chunk_size=self.args.chunk_size,
            clip_dim=self.args.clip_dim,
            sensor_encoder_type=self.args.sensor_encoder_type,
            sensor_mlp_hidden_dim=self.args.sensor_mlp_hidden_dim,
            sensor_transformer_dim=self.args.sensor_transformer_dim,
            sensor_transformer_num_heads=self.args.sensor_transformer_num_heads,
            sensor_transformer_num_layers=self.args.sensor_transformer_num_layers,
            sensor_transformer_dropout=self.args.sensor_transformer_dropout,
            sensor_transformer_dim_feedforward=self.args.sensor_transformer_dim_feedforward,
            feature_backbone=self.args.feature_backbone,
            feature_norm=self.args.feature_norm,
            feature_num_groups=self.args.feature_num_groups,
            feature_weights=self.args.feature_weights,
            feature_restore_path=self.args.feature_restore_path,
            freeze_vision=self.args.freeze_vision,
            init_logit_scale=self.args.init_logit_scale,
            init_logit_bias=self.args.init_logit_bias,
        ).to(self.device)
        self.optimizer = torch.optim.AdamW(
            (param for param in self.model.parameters() if param.requires_grad),
            lr=self.args.lr,
            weight_decay=self.args.weight_decay,
        )
        self.best_info = {"epoch": -1, "val_loss": np.inf}
        self.start_epoch = 0

    # ----------------------------------------------------------- dataloader
    def make_dataloader(self, filenames, shuffle):
        if not (shuffle and self.args.contact_sampling):
            return super().make_dataloader(filenames, shuffle)

        dataset = self.DatasetClass(
            filenames, self.model_meta_info, self.args.enable_rmb_cache
        )
        distances, contact_flags, episode_ids = [], [], []
        contact_threshold = self.model_meta_info["anchor"]["contact_threshold"]
        for episode_idx, filename in enumerate(filenames):
            distance_seq, contact_mag = self._anchor_step_cache[filename]
            distances.append(distance_seq)
            contact_flags.append(contact_mag > contact_threshold)
            episode_ids.append(np.full(distance_seq.shape[0], episode_idx))
        distances = np.concatenate(distances)
        if distances.shape[0] != len(dataset):
            raise RuntimeError(
                f"[{self.__class__.__name__}] sampler step count {distances.shape[0]} "
                f"does not match dataset length {len(dataset)}."
            )

        sampler, info = build_sampler(
            distances,
            np.concatenate(contact_flags),
            np.concatenate(episode_ids),
            batch_size=self.args.batch_size,
            d_th=self.model_meta_info["anchor"]["d_th"],
            contact_sample_weight=self.args.contact_sample_weight,
            hard_negative_ratio=self.args.hard_negative_ratio,
        )
        print(f"[{self.__class__.__name__}] contact sampling: {info}")

        persistent_workers = self.args.num_workers > 0
        dataloader_kwargs = {
            "dataset": dataset,
            "pin_memory": torch.cuda.is_available(),
            "num_workers": self.args.num_workers,
            "persistent_workers": persistent_workers,
        }
        if persistent_workers:
            dataloader_kwargs["prefetch_factor"] = 4
        if isinstance(sampler, HardNegativeBatchSampler):
            dataloader_kwargs["batch_sampler"] = sampler
        else:
            dataloader_kwargs["batch_size"] = self.args.batch_size
            dataloader_kwargs["sampler"] = sampler
        return DataLoader(**dataloader_kwargs)

    # ----------------------------------------------------------------- loss
    def compute_loss(self, batch):
        canonical_loss_type = CONTRASTIVE_LOSS_ALIASES.get(self.args.contrastive_loss_type)
        sensor_embeddings = self.model.encode_sensor(batch["sensor"])
        loss_terms = {}
        loss = None

        def accumulate(current, term):
            return term if current is None else current + term

        if self.args.anchor_loss_weight > 0.0:
            anchor_embedding = self.model.encode_anchor(batch)
            per_sensor_losses = []
            for sensor_embedding in sensor_embeddings.values():
                if canonical_loss_type == "infonce":
                    per_sensor_losses.append(
                        _pair_infonce_loss(
                            anchor_embedding, sensor_embedding, self.model.logit_scale
                        )
                    )
                else:
                    per_sensor_losses.append(
                        _pair_sigmoid_pairwise_loss(
                            anchor_embedding,
                            sensor_embedding,
                            self.model.logit_scale,
                            self.model.logit_bias,
                        )
                    )
            anchor_loss = torch.stack(per_sensor_losses).mean()
            loss_terms["anchor_contrastive_loss"] = anchor_loss
            loss = accumulate(loss, self.args.anchor_loss_weight * anchor_loss)

        if self.args.image_anchor_weight > 0.0:
            image_embeddings = self.model.encode_images(batch["images"])
            if canonical_loss_type == "infonce":
                image_loss = compute_multi_sensor_infonce_loss(
                    image_embeddings, sensor_embeddings, self.model.logit_scale
                )
            else:
                image_loss = compute_multi_sensor_sigmoid_pairwise_loss(
                    image_embeddings,
                    sensor_embeddings,
                    self.model.logit_scale,
                    self.model.logit_bias,
                )
            loss_terms["image_contrastive_loss"] = image_loss
            loss = accumulate(loss, self.args.image_anchor_weight * image_loss)

        if (
            self.args.sensor_pair_contrastive_weight > 0.0
            and len(sensor_embeddings) >= 2
        ):
            if canonical_loss_type == "infonce":
                sensor_pair_loss = compute_sensor_pair_infonce_loss(
                    sensor_embeddings, self.model.logit_scale
                )
            else:
                sensor_pair_loss = compute_sensor_pair_sigmoid_pairwise_loss(
                    sensor_embeddings, self.model.logit_scale, self.model.logit_bias
                )
            loss_terms["sensor_pair_contrastive_loss"] = sensor_pair_loss
            loss = accumulate(
                loss, self.args.sensor_pair_contrastive_weight * sensor_pair_loss
            )

        loss_terms["loss"] = loss
        return loss, loss_terms

    def print_run_info(self):
        super().print_run_info()
        anchor_total, anchor_trainable = self.count_module_parameters(self.model.anchor_encoder)
        anchor_meta = self.model_meta_info["anchor"]
        print(
            f"[{self.__class__.__name__}] Anchor pretraining\n"
            f"  - anchor components: {self.anchor_components.enabled()}\n"
            f"  - proprio keys: {self.args.proprio_keys} (dim={anchor_meta['proprio_dim']})\n"
            f"  - action keys: {self.args.action_keys} (dim={anchor_meta['action_dim']}, horizon={self.args.action_horizon})\n"
            f"  - contact source: {self.args.contact_source_key} (threshold={anchor_meta['contact_threshold']:.4f})\n"
            f"  - distance key: {self.args.distance_key} dims={self.args.distance_dims} (d_th={anchor_meta['d_th']:.4f})\n"
            f"  - anchor encoder: {self.args.anchor_encoder_type} (total={anchor_total:.2e}, trainable={anchor_trainable:.2e})\n"
            f"  - loss weights: anchor={self.args.anchor_loss_weight}, image={self.args.image_anchor_weight}, "
            f"sensor_pair={self.args.sensor_pair_contrastive_weight}\n"
            f"  - contact sampling: {self.args.contact_sampling} "
            f"(weight={self.args.contact_sample_weight}, hard_negative_ratio={self.args.hard_negative_ratio})"
        )

