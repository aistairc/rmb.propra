import importlib
import sys
from pathlib import Path

import matplotlib

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

matplotlib.use("Agg")

import rmb_propra  # noqa: F401
from robo_manip_baselines.bin.Rollout import RolloutMain as RmbRolloutMain
from robo_manip_baselines.common import camel_to_snake, remove_prefix
from rmb_propra.common.RmbCompat import apply_rmb_multisensor_patches
from rmb_propra.policy import POLICY_MODULES


class RolloutMainUR5eMultiSensor(RmbRolloutMain):
    operation_parent_module_str = "rmb_propra.envs.operation"
    custom_policies = POLICY_MODULES
    policy_choices = RmbRolloutMain.policy_choices + list(custom_policies.keys())

    def run(self):
        if "Isaac" in self.args.env:
            from isaacgym import gymapi, gymtorch, gymutil  # noqa: F401

        operation_module = importlib.import_module(
            f"{self.operation_parent_module_str}.Operation{self.args.env}"
        )
        operation_env_class = getattr(operation_module, f"Operation{self.args.env}")

        if self.args.policy in self.custom_policies:
            policy_module_name = self.custom_policies[self.args.policy]
        else:
            policy_module_name = (
                f"{self.policy_parent_module_str}.{camel_to_snake(self.args.policy)}"
            )
        policy_module = importlib.import_module(policy_module_name)
        rollout_policy_class = getattr(policy_module, f"Rollout{self.args.policy}")

        class Rollout(operation_env_class, rollout_policy_class):
            @property
            def policy_name(self):
                return remove_prefix(rollout_policy_class.__name__, "Rollout")

        if self.args.config is None:
            config = {}
        else:
            import yaml

            with open(self.args.config, "r") as f:
                config = yaml.safe_load(f)

        rollout = Rollout(**config)
        rollout.run()


if __name__ == "__main__":
    apply_rmb_multisensor_patches()
    main = RolloutMainUR5eMultiSensor()
    main.run()
