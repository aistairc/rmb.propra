from rmb_propra.common.RmbCompat import apply_rmb_multisensor_patches


apply_rmb_multisensor_patches()

from robo_manip_baselines.bin.Teleop import TeleopMain


class TeleopMainUR5eMultiSensor(TeleopMain):
    operation_parent_module_str = "rmb_propra.envs.operation"


if __name__ == "__main__":
    main = TeleopMainUR5eMultiSensor()
    main.run()
