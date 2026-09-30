"""PROPRA pretraining for the fingertip sensor encoders.
- ``PretrainPropra``      : PROPRA (PROprioceptive-and-PRoactive Anchoring). Each
  sensor history is aligned independently with an anchor built from
  proprioception and near-future (proactive) actions.
- ``PretrainImageAnchor`` : image-anchored baseline (each sensor is aligned with
  the camera image of the same time step).
- ``AnchorInput``         : anchor-input assembly (proprio + action chunk + contact flag + approach)
- ``ContactSampling``     : contact/transition-interval sampling and hard-negative batching
- ``RunPretrainDemo``     : end-to-end smoke test on random tensors
Both methods write the same checkpoint format, which ``Train FingertipSensorPolicy
--feature_restore_path`` restores (image backbone + sensor encoders).
"""

from .PretrainImageAnchor import PretrainImageAnchor
from .PretrainPropra import PretrainPropra

__all__ = ["PretrainImageAnchor", "PretrainPropra"]
