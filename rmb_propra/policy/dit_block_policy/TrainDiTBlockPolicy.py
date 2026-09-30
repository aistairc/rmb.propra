import os

import torch
from tqdm import tqdm

from robo_manip_baselines.common import RmbData, TrainBase

from ...common.DataUtils import get_task_desc_from_rmb_data
from .DiTBlockPolicy import build_dit_block_policy_from_meta_info
from .DiTBlockPolicyDataset import DiTBlockPolicyDataset

os.environ["TOKENIZERS_PARALLELISM"] = "false"


class TrainDiTBlockPolicy(TrainBase):
    DatasetClass = DiTBlockPolicyDataset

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

    def set_additional_args(self, parser):
        parser.set_defaults(enable_rmb_cache=True)
        parser.set_defaults(norm_type="limits")
        parser.set_defaults(batch_size=64)
        parser.set_defaults(num_epochs=500)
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
            default=8,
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
            "--feature_backbone",
            type=int,
            default=18,
            choices=[18, 34, 50],
            help="ResNet feature backbone depth",
        )
        parser.add_argument(
            "--feature_norm",
            type=str,
            default="group_norm",
            choices=["group_norm", "batch_norm"],
            help="normalization used in the image tokenizer",
        )
        parser.add_argument(
            "--feature_num_groups",
            type=int,
            default=16,
            help="number of groups used when feature_norm=group_norm",
        )
        parser.add_argument(
            "--feature_weights",
            type=str,
            default="IMAGENET1K_V1",
            help="torchvision pretrained weights enum name",
        )
        parser.add_argument(
            "--feature_restore_path",
            type=str,
            default="",
            help="optional checkpoint for tokenizer weights",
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

    def setup_model_meta_info(self):
        super().setup_model_meta_info()

        task_desc_list = set()
        for filename in self.all_filenames:
            with RmbData(filename) as rmb_data:
                task_desc = get_task_desc_from_rmb_data(rmb_data)
                if task_desc == "":
                    raise ValueError(
                        f"[{self.__class__.__name__}] task_desc is empty in {filename}. "
                        "Set it with misc/RefineRmbData.py before training."
                    )
                task_desc_list.add(task_desc)
        self.task_desc_list = tuple(sorted(task_desc_list))

        self.model_meta_info["data"]["image_size"] = list(self.args.image_size)
        self.model_meta_info["data"]["horizon"] = self.args.horizon
        self.model_meta_info["data"]["n_obs_steps"] = self.args.n_obs_steps
        self.model_meta_info["data"]["n_action_steps"] = self.args.n_action_steps
        self.model_meta_info["data"]["task_desc_list"] = self.task_desc_list
        self.model_meta_info["train"]["weight_decay"] = self.args.weight_decay

        self.model_meta_info["policy"].update(
            {
                "language_conditioned": True,
                "feature_backbone": self.args.feature_backbone,
                "feature_norm": self.args.feature_norm,
                "feature_num_groups": self.args.feature_num_groups,
                "feature_weights": self.args.feature_weights,
                "feature_restore_path": self.args.feature_restore_path,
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
        print(f"  - task desc num: {len(self.task_desc_list)}")
        print(f"  - feature backbone: resnet{self.args.feature_backbone}")
        print(f"  - feature norm: {self.args.feature_norm}")
        print(f"  - dropout: {self.args.dropout}")
        print(f"  - hidden dim: {self.args.hidden_dim}")
        print(f"  - num blocks: {self.args.num_blocks}")
        print(f"  - nhead: {self.args.nhead}")
        print(f"  - text encoder: {self.args.text_encoder_name}")
        print(
            "  - diffusion steps: "
            f"train {self.args.train_diffusion_steps}, eval {self.args.eval_diffusion_steps}"
        )

    def setup_policy(self):
        from diffusers.optimization import get_scheduler
        from sentence_transformers import SentenceTransformer

        self.text_encoder = SentenceTransformer(self.args.text_encoder_name)
        self.model_meta_info["policy"]["task_emb_dim"] = (
            self.text_encoder.get_sentence_embedding_dimension()
        )
        self.policy = build_dit_block_policy_from_meta_info(self.model_meta_info)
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
