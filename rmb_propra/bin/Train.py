import importlib
import sys
from pathlib import Path

from robo_manip_baselines.bin.Train import TrainMain as RmbTrainMain
from rmb_propra.common.RmbCompat import apply_rmb_multisensor_patches

import rmb_propra  # noqa: F401
from robo_manip_baselines.common import camel_to_snake
from rmb_propra.policy import POLICY_MODULES

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


class TrainMainRmbMultiSensor(RmbTrainMain):
    custom_policies = POLICY_MODULES
    policy_choices = RmbTrainMain.policy_choices + list(custom_policies.keys())

    def run(self):
        if self.args.policy in self.custom_policies:
            policy_module_name = self.custom_policies[self.args.policy]
        else:
            policy_module_name = (
                f"{self.policy_parent_module_str}.{camel_to_snake(self.args.policy)}"
            )
        policy_module = importlib.import_module(policy_module_name)
        train_policy_class = getattr(policy_module, f"Train{self.args.policy}")

        train = train_policy_class()
        train.run()
        train.close()


if __name__ == "__main__":
    apply_rmb_multisensor_patches()
    main = TrainMainRmbMultiSensor()
    main.run()
