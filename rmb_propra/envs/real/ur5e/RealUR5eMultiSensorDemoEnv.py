import numpy as np

from .RealUR5eMultiSensorEnvBase import RealUR5eMultiSensorEnvBase


class RealUR5eMultiSensorDemoEnv(RealUR5eMultiSensorEnvBase):
    def __init__(self, **kwargs):
        super().__init__(
            init_qpos=np.array(
                [
                    1.18000162,
                    -1.91696992,
                    1.5561803,
                    -1.21203147,
                    -1.57465679,
                    -0.39695961,
                    0.0,
                ]
            ),
            **kwargs,
        )

    def modify_world(self, world_idx=None, cumulative_idx=None):
        if world_idx is None:
            world_idx = 0
        return world_idx

