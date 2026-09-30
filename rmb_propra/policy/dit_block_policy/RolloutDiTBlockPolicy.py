import cv2
import matplotlib.pylab as plt
import numpy as np
import torch
from robo_manip_baselines.common import DataKey
from robo_manip_baselines.common import RolloutBase, denormalize_data

from ...models.ImageEncoder import normalize_rgb_tensor
from .DiTBlockPolicy import build_dit_block_policy_from_meta_info


class RolloutDiTBlockPolicy(RolloutBase):
    require_task_desc = True

    def setup_policy(self):
        from sentence_transformers import SentenceTransformer

        self.policy = build_dit_block_policy_from_meta_info(self.model_meta_info)
        self.print_policy_info()
        print(f"  - text encoder: {self.model_meta_info['policy']['text_encoder_name']}")
        print(
            "  - diffusion steps: "
            f"train {self.model_meta_info['policy']['train_diffusion_steps']}, "
            f"eval {self.model_meta_info['policy']['eval_diffusion_steps']}"
        )
        print(
            "  - feature backbone: "
            f"resnet{self.model_meta_info['policy']['feature_backbone']}"
        )
        print(
            f"  - image size: {self.model_meta_info['data']['image_size']}, "
            f"obs steps: {self.model_meta_info['data']['n_obs_steps']}, "
            f"action steps: {self.model_meta_info['data']['n_action_steps']}"
        )
        self.load_ckpt()
        self.text_encoder = SentenceTransformer(
            self.model_meta_info["policy"]["text_encoder_name"]
        )
        self.task_text_emb_map = {}

    def setup_plot(self):
        fig_ax = plt.subplots(
            2,
            len(self.camera_names),
            figsize=(13.5, 6.0),
            dpi=60,
            squeeze=False,
            constrained_layout=True,
        )
        super().setup_plot(fig_ax)

    def reset_variables(self):
        super().reset_variables()
        self.images_buf = None
        self.policy_action_buf = None
        self.task_text_emb_map = {}

    def preprocess_policy_image(self, image):
        image = cv2.resize(image, tuple(self.model_meta_info["data"]["image_size"]))
        image = np.moveaxis(image, -1, -3)
        image = torch.tensor(image, dtype=torch.uint8)
        image = self.image_transforms(image)
        return normalize_rgb_tensor(image)

    def update_images_buf(self):
        images = [
            self.preprocess_policy_image(self.info["rgb_images"][camera_name])
            for camera_name in self.camera_names
        ]

        n_obs_steps = self.model_meta_info["data"]["n_obs_steps"]
        if self.images_buf is None:
            self.images_buf = [[image for _ in range(n_obs_steps)] for image in images]
            return

        for single_camera_buf, image in zip(self.images_buf, images):
            single_camera_buf.pop(0)
            single_camera_buf.append(image)

    def get_image_history(self):
        return [
            torch.stack(single_camera_buf, dim=0)[torch.newaxis].to(self.device)
            for single_camera_buf in self.images_buf
        ]

    def infer_policy(self):
        self.update_images_buf()

        if self.policy_action_buf is None or len(self.policy_action_buf) == 0:
            input_data = {}
            if len(self.state_keys) > 0:
                input_data["state"] = self.get_state()
            input_data["task_emb"] = self.get_task_emb(self.args.task_desc).to(self.device)
            for camera_name, image_history in zip(
                self.camera_names, self.get_image_history()
            ):
                input_data[DataKey.get_rgb_image_key(camera_name)] = image_history
            action_chunk = self.policy.predict_action(input_data)["action"][0]
            self.policy_action_buf = list(
                action_chunk.detach().cpu().numpy().astype(np.float64)
            )

        self.policy_action = denormalize_data(
            self.policy_action_buf.pop(0), self.model_meta_info["action"]
        )
        self.policy_action_list = np.concatenate(
            [self.policy_action_list, self.policy_action[np.newaxis]]
        )

    def get_task_emb(self, task_text):
        if task_text not in self.task_text_emb_map:
            self.task_text_emb_map[task_text] = self.text_encoder.encode(
                [task_text], convert_to_tensor=True, device="cpu"
            )
        return self.task_text_emb_map[task_text]

    def draw_plot(self):
        for _ax in np.ravel(self.ax):
            _ax.cla()
            _ax.axis("off")

        self.plot_images(self.ax[0, 0 : len(self.camera_names)])
        self.plot_action(self.ax[1, 0])

        self.canvas.draw()
        cv2.imshow(
            self.policy_name,
            cv2.cvtColor(np.asarray(self.canvas.buffer_rgba()), cv2.COLOR_RGB2BGR),
        )
