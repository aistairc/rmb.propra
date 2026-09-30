"""Policies provided by this package, keyed by the name used on the command line."""

POLICY_MODULES = {
    "DiTBlockPolicy": "rmb_propra.policy.dit_block_policy",
    "FingertipSensorPolicy": "rmb_propra.policy.fingertip_sensor_policy",
}

# Stage-1 (encoder) pretraining entry points: name -> module holding Pretrain<name>.
PRETRAIN_MODULES = {
    "Propra": "rmb_propra.pretrain",
    "ImageAnchor": "rmb_propra.pretrain",
    "DiTBlockPolicy": "rmb_propra.policy.dit_block_policy",
}
