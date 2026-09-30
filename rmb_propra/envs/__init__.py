import robo_manip_baselines.envs  # noqa: F401
from gymnasium.envs.registration import register

register(
    id="rmb_propra/RealUR5eMultiSensorDemoEnv-v0",
    entry_point="rmb_propra.envs.real.ur5e:RealUR5eMultiSensorDemoEnv",
)
