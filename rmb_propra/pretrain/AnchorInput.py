"""Anchor-input assembly for PROPRA pretraining.
The anchor is the shared, sensor-agnostic reference that every fingertip sensor
as follows:
    anchor_input = concat([
        proprio,          # EE pose + gripper opening
        action_chunk,     # near-future (proactive) action sequence
        contact_flag,     # optional: tactile-derived contact ON/OFF (0/1)
        approach_signal,  # optional: proximity-derived approach speed = -d(distance)/dt
    ])

The paper's anchor uses proprio + action_chunk (the defaults of AnchorComponents).
"""

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class AnchorComponents:
    """Per-component on/off switches for the anchor input vector."""

    proprio: bool = True
    action: bool = True
    contact: bool = False
    approach: bool = False

    def enabled(self):
        return [
            name
            for name in ("proprio", "action", "contact", "approach")
            if getattr(self, name)
        ]

    def any(self):
        return bool(self.enabled())

    def input_dim(self, proprio_dim, action_dim, action_horizon):
        """Flat anchor vector length for the given data geometry."""
        dim = 0
        if self.proprio:
            dim += proprio_dim
        if self.action:
            dim += action_dim * action_horizon
        if self.contact:
            dim += 1
        if self.approach:
            dim += 1
        return dim


def auto_contact_threshold(tactile_magnitudes, percentile):
    """Data-driven contact threshold from per-step tactile magnitudes."""
    values = np.asarray(tactile_magnitudes, dtype=np.float64).ravel()
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("cannot derive a contact threshold from an empty array")
    return float(np.percentile(np.abs(values), percentile))


def compute_contact_flag(tactile, threshold):
    """Binary contact flag from a tactile history tensor.

    Args:
        tactile: ``[B, L, C]`` (or ``[B, L]``) tactile history.
        threshold: contact is ON when the mean absolute tactile magnitude at
            the most recent step exceeds it.
    Returns:
        ``[B, 1]`` float tensor of 0/1 flags.
    """
    if tactile.ndim == 2:
        tactile = tactile.unsqueeze(-1)
    magnitude = tactile[:, -1].abs().mean(dim=-1)  # most recent step
    return (magnitude > threshold).float().unsqueeze(-1)


def compute_approach_signal(distance, dt, window):
    """Approach speed ``-d(distance)/dt`` from a distance history tensor.

    Args:
        distance: ``[B, L]`` or ``[B, L, C]`` distance history (channels are
            averaged first).
        dt: seconds per step.
        window: number of trailing steps used for the finite difference.
    Returns:
        ``[B, 1]`` float tensor; positive while approaching.
    """
    if distance.ndim == 3:
        distance = distance.mean(dim=-1)
    window = max(1, min(int(window), distance.shape[1] - 1))
    speed = -(distance[:, -1] - distance[:, -1 - window]) / (window * dt)
    return speed.unsqueeze(-1)


def build_anchor_input(
    proprio=None,
    action_chunk=None,
    contact_flag=None,
    approach_signal=None,
    *,
    components,
):
    """Concatenate the enabled anchor components into one flat vector.

    Args:
        proprio: ``[B, proprio_dim]``
        action_chunk: ``[B, H, action_dim]`` or already-flat ``[B, H*action_dim]``
        contact_flag: ``[B, 1]``
        approach_signal: ``[B, 1]``
        components: :class:`AnchorComponents` deciding which parts are used. A
            part that is enabled but passed as None is an error.
    Returns:
        ``[B, anchor_input_dim]`` float tensor.
    """
    parts = []
    if components.proprio:
        if proprio is None:
            raise ValueError("AnchorComponents.proprio is enabled but proprio is None")
        parts.append(proprio)
    if components.action:
        if action_chunk is None:
            raise ValueError("AnchorComponents.action is enabled but action_chunk is None")
        parts.append(action_chunk.flatten(start_dim=1))
    if components.contact:
        if contact_flag is None:
            raise ValueError("AnchorComponents.contact is enabled but contact_flag is None")
        parts.append(contact_flag)
    if components.approach:
        if approach_signal is None:
            raise ValueError(
                "AnchorComponents.approach is enabled but approach_signal is None"
            )
        parts.append(approach_signal)
    if not parts:
        raise ValueError("no anchor component enabled")
    return torch.cat(parts, dim=-1)
