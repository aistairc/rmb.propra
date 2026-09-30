import os

import numpy as np
import torch
from tqdm import tqdm

from robo_manip_baselines.common import DataKey, RmbData, TrainBase
from robo_manip_baselines.common.utils.DataUtils import get_skipped_data_seq

from ...common.DataUtils import get_task_desc_from_rmb_data
from .FingertipSensorPolicy import (
    build_fingertip_sensor_policy_from_meta_info,
    get_sensor_meta_info,
    load_feature_restore_metadata,
)
from .FingertipSensorPolicyDataset import FingertipSensorPolicyDataset

os.environ["TOKENIZERS_PARALLELISM"] = "false"


class TrainFingertipSensorPolicy(TrainBase):
    DatasetClass = FingertipSensorPolicyDataset

    def setup_args(self, parser=None, argv=None):
        super().setup_args(parser=parser, argv=argv)

        expected_horizon = self.args.n_obs_steps + self.args.n_action_steps - 1
        if self.args.horizon is None:
            self.args.horizon = expected_horizon
        elif self.args.horizon != expected_horizon:
            raise ValueError(
                f"[{self.__class__.__name__}] horizon must match "
                f"n_obs_steps + n_action_steps - 1 ({expected_horizon})."
            )
        if (
            self.args.sensor_transformer_dim
            % self.args.sensor_transformer_num_heads
            != 0
        ):
            raise ValueError(
                f"[{self.__class__.__name__}] sensor_transformer_dim must be divisible "
                "by sensor_transformer_num_heads."
            )

    def set_additional_args(self, parser):
        parser.set_defaults(enable_rmb_cache=True)
        parser.set_defaults(norm_type="limits")
        parser.set_defaults(batch_size=64)
        parser.set_defaults(num_epochs=1000)
        parser.set_defaults(skip=5)
        parser.set_defaults(lr=1e-4)

        parser.add_argument(
            "--weight_decay", type=float, default=1e-6, help="weight decay"
        )
        parser.add_argument(
            "--horizon",
            type=int,
            default=None,
            help="window length used to build observation and action chunks",
        )
        parser.add_argument(
            "--n_obs_steps",
            type=int,
            default=2,
            help="number of past image observations used by the policy",
        )
        parser.add_argument(
            "--n_action_steps",
            type=int,
            default=16,
            help="number of actions predicted at once",
        )
        parser.add_argument(
            "--image_size",
            type=int,
            nargs=2,
            default=[224, 224],
            help="image size as (width, height) after resize",
        )

        parser.add_argument(
            "--feature_restore_path",
            type=str,
            default="",
            help="optional pretrain checkpoint (typically pretrain_best.ckpt) used to restore pretrained encoders",
        )
        parser.add_argument(
            "--sensor_keys",
            type=str,
            nargs="*",
            default=None,
            choices=DataKey.MEASURED_DATA_KEYS,
            help="sensor keys used by the sensor encoder; defaults to pretrain metadata when restore metadata is available",
        )
        parser.add_argument(
            "--sensor_chunk_size",
            type=int,
            default=50,
            help="sensor history length used by the sensor encoder",
        )
        parser.add_argument(
            "--sensor_mlp_hidden_dim",
            type=int,
            default=256,
            help="hidden dim of the scratch sensor encoder MLP",
        )
        parser.add_argument(
            "--sensor_encoder_type",
            type=str,
            default="transformer",
            choices=["mlp", "transformer"],
            help="sensor encoder architecture used for scratch sensor training",
        )
        parser.add_argument(
            "--sensor_transformer_dim",
            type=int,
            default=128,
            help="transformer token dim for scratch sensor sequence encoding",
        )
        parser.add_argument(
            "--sensor_transformer_num_heads",
            type=int,
            default=8,
            help="number of attention heads in the scratch sensor transformer encoder",
        )
        parser.add_argument(
            "--sensor_transformer_num_layers",
            type=int,
            default=4,
            help="number of layers in the scratch sensor transformer encoder",
        )
        parser.add_argument(
            "--sensor_transformer_dropout",
            type=float,
            default=0.1,
            help="dropout used in the scratch sensor transformer encoder",
        )
        parser.add_argument(
            "--sensor_transformer_dim_feedforward",
            type=int,
            default=512,
            help="feedforward width used in the scratch sensor transformer encoder",
        )
        parser.add_argument(
            "--sensor_aug_std",
            type=float,
            default=0.0,
            help="sensor history augmentation std",
        )
        parser.add_argument(
            "--dropout", type=float, default=0.1, help="dropout in DiT blocks"
        )
        parser.add_argument(
            "--hidden_dim", type=int, default=512, help="hidden dimension in DiT"
        )
        parser.add_argument(
            "--num_blocks", type=int, default=6, help="number of DiT blocks"
        )
        parser.add_argument(
            "--nhead", type=int, default=8, help="number of transformer heads"
        )
        parser.add_argument(
            "--dim_feedforward",
            type=int,
            default=2048,
            help="feedforward dimension in DiT blocks",
        )
        parser.add_argument(
            "--train_diffusion_steps",
            type=int,
            default=100,
            help="number of train-time diffusion steps",
        )
        parser.add_argument(
            "--eval_diffusion_steps",
            type=int,
            default=8,
            help="number of inference-time diffusion steps",
        )
        parser.add_argument(
            "--warmup_steps",
            type=int,
            default=2000,
            help="scheduler warmup steps",
        )
        parser.add_argument(
            "--text_encoder_name",
            type=str,
            default="sentence-transformers/all-MiniLM-L6-v2",
            help="sentence-transformers model name for task description encoding",
        )
        parser.set_defaults(language_conditioned=False)
        parser.add_argument(
            "--language_conditioned",
            dest="language_conditioned",
            action="store_true",
            help="enable task-description language conditioning during training",
        )
        parser.add_argument(
            "--no_language_conditioned",
            dest="language_conditioned",
            action="store_false",
            help="disable task-description language conditioning during training",
        )

    def setup_model_meta_info(self):
        super().setup_model_meta_info()

        restore_meta_info = load_feature_restore_metadata(self.args.feature_restore_path)
        self.restore_meta_info = restore_meta_info
        if self.args.feature_restore_path and restore_meta_info is None:
            raise ValueError(
                f"[{self.__class__.__name__}] Failed to load model_meta_info for "
                f"feature_restore_path={self.args.feature_restore_path}."
            )

        if self.args.sensor_keys is None or len(self.args.sensor_keys) == 0:
            sensor_keys = []
            sensor_chunk_size = 0
        elif restore_meta_info is not None:
            restored_sensor_keys = list(
                get_sensor_meta_info(restore_meta_info).get("keys", [])
            )
            sensor_keys = list(self.args.sensor_keys)
            if sensor_keys != restored_sensor_keys:
                raise ValueError(
                    f"[{self.__class__.__name__}] sensor_keys must match the pretrain "
                    f"checkpoint order: {restored_sensor_keys}"
                )
            sensor_chunk_size = (
                self.args.sensor_chunk_size
                if self.args.sensor_chunk_size is not None
                else restore_meta_info["data"]["chunk_size"]
            )
            if sensor_chunk_size != restore_meta_info["data"]["chunk_size"]:
                raise ValueError(
                    f"[{self.__class__.__name__}] sensor_chunk_size must match the pretrain "
                    f"checkpoint value {restore_meta_info['data']['chunk_size']}."
                )
            if len(sensor_keys) == 0:
                raise ValueError(
                    f"[{self.__class__.__name__}] pretrain checkpoint has no sensor_keys."
                )
        else:
            if self.args.sensor_chunk_size is None or self.args.sensor_chunk_size <= 0:
                raise ValueError(
                    f"[{self.__class__.__name__}] sensor_chunk_size must be positive for "
                    "scratch sensor training."
                )
            sensor_keys = list(self.args.sensor_keys)
            sensor_chunk_size = int(self.args.sensor_chunk_size)

        self.sensor_keys = sensor_keys
        self.sensor_chunk_size = sensor_chunk_size

        task_desc_list = set()
        for filename in self.all_filenames:
            with RmbData(filename) as rmb_data:
                task_desc = get_task_desc_from_rmb_data(rmb_data)
                if self.args.language_conditioned and task_desc == "":
                    raise ValueError(
                        f"[{self.__class__.__name__}] task_desc is empty in {filename}. "
                        "Set it with misc/RefineRmbData.py before training."
                    )
                if task_desc != "":
                    task_desc_list.add(task_desc)
        self.task_desc_list = tuple(sorted(task_desc_list))

        self.model_meta_info["data"]["image_size"] = list(self.args.image_size)
        self.model_meta_info["data"]["horizon"] = self.args.horizon
        self.model_meta_info["data"]["n_obs_steps"] = self.args.n_obs_steps
        self.model_meta_info["data"]["n_action_steps"] = self.args.n_action_steps
        self.model_meta_info["data"]["sensor_chunk_size"] = self.sensor_chunk_size
        self.model_meta_info["data"]["sensor_step_dim"] = (
            restore_meta_info["data"].get("sensor_step_dim", 0)
            if restore_meta_info is not None and len(self.sensor_keys) > 0
            else 0
        )
        self.model_meta_info["data"]["task_desc_list"] = self.task_desc_list
        self.model_meta_info["train"]["weight_decay"] = self.args.weight_decay
        self.model_meta_info["sensor"] = {
            "keys": list(self.sensor_keys),
            "aug_std": self.args.sensor_aug_std,
            "per_key": {},
        }

        self.model_meta_info["policy"].update(
            {
                "language_conditioned": self.args.language_conditioned,
                "feature_restore_path": self.args.feature_restore_path,
                "sensor_encoder_type": self.args.sensor_encoder_type,
                "sensor_mlp_hidden_dim": self.args.sensor_mlp_hidden_dim,
                "sensor_transformer_dim": self.args.sensor_transformer_dim,
                "sensor_transformer_num_heads": self.args.sensor_transformer_num_heads,
                "sensor_transformer_num_layers": self.args.sensor_transformer_num_layers,
                "sensor_transformer_dropout": self.args.sensor_transformer_dropout,
                "sensor_transformer_dim_feedforward": self.args.sensor_transformer_dim_feedforward,
                "dropout": self.args.dropout,
                "hidden_dim": self.args.hidden_dim,
                "num_blocks": self.args.num_blocks,
                "nhead": self.args.nhead,
                "dim_feedforward": self.args.dim_feedforward,
                "train_diffusion_steps": self.args.train_diffusion_steps,
                "eval_diffusion_steps": self.args.eval_diffusion_steps,
                "warmup_steps": self.args.warmup_steps,
                "text_encoder_name": self.args.text_encoder_name,
            }
        )

    def set_data_stats(self):
        super().set_data_stats()
        if len(self.sensor_keys) == 0:
            self.model_meta_info["sensor"].update(
                self.calc_stats_from_seq(np.zeros((1, 0), dtype=np.float64))
            )
            return
        if (
            len(self.sensor_keys) > 0 and self.restore_meta_info is not None
        ):
            restored_sensor_meta = get_sensor_meta_info(self.restore_meta_info)
            if restored_sensor_meta.get("keys", []) != list(self.sensor_keys):
                raise ValueError(
                    f"[{self.__class__.__name__}] restore metadata sensor_keys do not match: "
                    f"{restored_sensor_meta.get('keys', [])}"
                )
            if len(restored_sensor_meta.get("per_key", {})) > 0:
                self.model_meta_info["sensor"]["per_key"] = {
                    sensor_key: {
                        **dict(restored_sensor_meta["per_key"][sensor_key]),
                        "step_dim": int(
                            np.asarray(
                                restored_sensor_meta["per_key"][sensor_key]["example"]
                            ).shape[-1]
                        ),
                    }
                    for sensor_key in self.sensor_keys
                }
                self.model_meta_info["data"]["sensor_step_dim"] = int(
                    sum(
                        sensor_meta["step_dim"]
                        for sensor_meta in self.model_meta_info["sensor"]["per_key"].values()
                    )
                )
            else:
                self.model_meta_info["sensor"].update(
                    {
                        key: value
                        for key, value in restored_sensor_meta.items()
                        if key not in {"keys", "aug_std", "per_key", "legacy_flat"}
                    }
                )
                self.model_meta_info["data"]["sensor_step_dim"] = int(
                    self.restore_meta_info["data"].get(
                        "sensor_step_dim",
                        np.asarray(restored_sensor_meta.get("example", np.zeros((1, 0)))).shape[
                            -1
                        ],
                    )
                )
            return

        per_key_stats = {}
        total_sensor_step_dim = 0
        for sensor_key in self.sensor_keys:
            all_sensor = []
            for filename in self.all_filenames:
                with RmbData(filename) as rmb_data:
                    all_sensor.append(
                        get_skipped_data_seq(rmb_data[sensor_key][:], sensor_key, self.args.skip)
                    )

            all_sensor = np.concatenate(all_sensor, dtype=np.float64)
            sensor_stats = self.calc_stats_from_seq(all_sensor)
            sensor_stats["step_dim"] = int(all_sensor.shape[1])
            sensor_stats["example"] = np.zeros(
                (self.sensor_chunk_size, sensor_stats["step_dim"]),
                dtype=np.float64,
            )
            total_sensor_step_dim += sensor_stats["step_dim"]
            per_key_stats[sensor_key] = sensor_stats

        self.model_meta_info["sensor"]["per_key"] = per_key_stats
        self.model_meta_info["data"]["sensor_step_dim"] = int(total_sensor_step_dim)

    def get_extra_norm_config(self):
        if self.args.norm_type == "limits":
            return {
                "out_min": -1.0,
                "out_max": 1.0,
            }
        return super().get_extra_norm_config()

    def to_device(self, data):
        if isinstance(data, torch.Tensor):
            return data.cuda(non_blocking=True)
        if isinstance(data, dict):
            return {key: self.to_device(value) for key, value in data.items()}
        return data

    def print_policy_detail(self):
        self.print_policy_info()
        print(
            f"  - horizon: {self.args.horizon}, obs steps: {self.args.n_obs_steps}, "
            f"action steps: {self.args.n_action_steps}"
        )
        print(f"  - image size: {self.args.image_size}")
        print(
            f"  - language conditioned: {self.args.language_conditioned}, "
            f"task desc num: {len(self.task_desc_list)}"
        )
        print("  - image tokenizer: ResNet-18")
        print(f"  - feature restore path: {self.args.feature_restore_path or '(none)'}")
        if len(self.sensor_keys) > 0:
            print(
                f"  - sensor keys: {self.sensor_keys}, sensor chunk size: {self.sensor_chunk_size}"
            )
            print(f"  - sensor encoder: {self.args.sensor_encoder_type}")
        print(f"  - dropout: {self.args.dropout}")
        print(f"  - hidden dim: {self.args.hidden_dim}")
        print(f"  - num blocks: {self.args.num_blocks}")
        print(f"  - nhead: {self.args.nhead}")
        if self.args.language_conditioned:
            print(f"  - text encoder: {self.args.text_encoder_name}")
        print(
            "  - diffusion steps: "
            f"train {self.args.train_diffusion_steps}, eval {self.args.eval_diffusion_steps}"
        )

    def setup_policy(self):
        from diffusers.optimization import get_scheduler

        self.text_encoder = None
        if self.args.language_conditioned:
            from sentence_transformers import SentenceTransformer

            self.text_encoder = SentenceTransformer(self.args.text_encoder_name)
            self.model_meta_info["policy"]["task_emb_dim"] = (
                self.text_encoder.get_sentence_embedding_dimension()
            )
        else:
            self.model_meta_info["policy"]["task_emb_dim"] = 0
        self.policy = build_fingertip_sensor_policy_from_meta_info(self.model_meta_info)
        self.optimizer = torch.optim.AdamW(
            self.policy.parameters(),
            lr=self.args.lr,
            betas=(0.95, 0.999),
            weight_decay=self.args.weight_decay,
            eps=1e-8,
        )
        self.lr_scheduler = get_scheduler(
            name="cosine",
            optimizer=self.optimizer,
            num_warmup_steps=self.args.warmup_steps,
            num_training_steps=len(self.train_dataloader) * self.args.num_epochs,
        )
        self.policy.cuda()

        self.print_policy_detail()

    def add_task_emb(self, data):
        if not self.args.language_conditioned:
            return data

        task_text = [
            self.task_desc_list[task_idx] for task_idx in data["task_idx"].tolist()
        ]
        task_emb = self.text_encoder.encode(
            task_text, convert_to_tensor=True, device="cuda"
        )
        task_emb = task_emb.clone().detach()

        data = dict(data)
        data["obs"] = dict(data["obs"])
        data["obs"]["task_emb"] = task_emb
        return data

    def compute_loss(self, data, policy=None):
        if self.args.language_conditioned:
            data = self.add_task_emb(data)
        return (policy or self.policy).compute_loss(data)

    def train_loop(self):
        self.optimizer.zero_grad(set_to_none=True)

        for epoch in tqdm(range(self.args.num_epochs)):
            self.policy.train()
            train_batch_results = []
            for data in self.train_dataloader:
                data = self.to_device(data)
                loss = self.compute_loss(data)
                loss.backward()
                self.optimizer.step()
                self.lr_scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)

                lr = self.optimizer.param_groups[0]["lr"]
                train_batch_results.append(
                    self.detach_batch_result({"loss": loss, "lr": lr})
                )
            self.log_epoch_summary(train_batch_results, "train", epoch)

            self.policy.eval()
            with torch.inference_mode():
                val_batch_results = []
                for data in self.val_dataloader:
                    data = self.to_device(data)
                    loss = self.compute_loss(data)
                    val_batch_results.append(self.detach_batch_result({"loss": loss}))
                epoch_summary = self.log_epoch_summary(val_batch_results, "val", epoch)
                self.update_best_ckpt(epoch_summary)

            self.policy.train()
            if epoch % max(self.args.num_epochs // 10, 1) == 0:
                self.save_current_ckpt(f"epoch{epoch:0>4}")

        self.save_current_ckpt("last")
        self.save_best_ckpt()

