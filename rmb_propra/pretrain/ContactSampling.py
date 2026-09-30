"""Contact/transition-interval sampling and hard-negative batching.
Everything here operates on plain numpy arrays indexed like the dataset, so
it composes with any ``torch.utils.data.Dataset`` without modifying it.
"""

import numpy as np
import torch
from torch.utils.data import Sampler


def auto_distance_threshold(distances, percentile):
    """Lower-percentile distance threshold (``d_th``) from the data distribution."""
    values = np.asarray(distances, dtype=np.float64).ravel()
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("cannot derive d_th from an empty distance array")
    return float(np.percentile(values, percentile))


def contact_flag_change_mask(contact_flags, episode_ids=None):
    """True where the contact flag toggles w.r.t. the previous step.

    Episode boundaries never count as changes when ``episode_ids`` is given.
    """
    flags = np.asarray(contact_flags).astype(np.int64).ravel()
    change = np.zeros(flags.shape[0], dtype=bool)
    if flags.shape[0] > 1:
        change[1:] = flags[1:] != flags[:-1]
    if episode_ids is not None:
        ids = np.asarray(episode_ids).ravel()
        change[1:] &= ids[1:] == ids[:-1]
    return change


def contact_transition_mask(distances, contact_flags, d_th, episode_ids=None):
    """``(distance < d_th) | contact_flag_change`` per dataset step."""
    distances = np.asarray(distances, dtype=np.float64).ravel()
    mask = distances < d_th
    if contact_flags is not None:
        mask |= contact_flag_change_mask(contact_flags, episode_ids)
    return mask


class ContactPrioritizedSampler(Sampler):
    """Weighted sampler that up-weights contact/transition steps.

    Masked steps are drawn ``contact_sample_weight`` times more often than
    unmasked ones (with replacement), keeping every step reachable.
    """

    def __init__(self, mask, contact_sample_weight, num_samples=None, generator=None):
        self.mask = np.asarray(mask, dtype=bool)
        weights = np.where(self.mask, float(contact_sample_weight), 1.0)
        self.weights = torch.as_tensor(weights, dtype=torch.double)
        self.num_samples = num_samples or len(self.mask)
        self.generator = generator

    def __len__(self):
        return self.num_samples

    def __iter__(self):
        indices = torch.multinomial(
            self.weights, self.num_samples, replacement=True, generator=self.generator
        )
        return iter(indices.tolist())


class HardNegativeBatchSampler(Sampler):
    """Batch sampler mixing base samples with cross-episode hard negatives.

    Each batch consists of:
      - ``1 - hard_negative_ratio`` base samples drawn with contact-prioritized
        weights (or uniformly when ``contact_sampling`` is off), and
      - ``hard_negative_ratio`` hard negatives: contact/transition steps from
        episodes *different* from the base samples' majority episode.

    Because the contrastive losses treat every off-diagonal pair in the batch
    as a negative, injecting contact steps from other episodes makes those
    negatives hard (similar sensor readings, different context).
    """

    def __init__(
        self,
        mask,
        episode_ids,
        batch_size,
        *,
        hard_negative_ratio,
        contact_sample_weight=1.0,
        drop_last=False,
        generator=None,
    ):
        self.mask = np.asarray(mask, dtype=bool)
        self.episode_ids = np.asarray(episode_ids).ravel()
        if self.mask.shape[0] != self.episode_ids.shape[0]:
            raise ValueError("mask and episode_ids must have the same length")
        self.batch_size = int(batch_size)
        self.num_hard = int(round(self.batch_size * float(hard_negative_ratio)))
        self.num_base = self.batch_size - self.num_hard
        self.drop_last = drop_last
        self.generator = generator

        weights = np.where(self.mask, float(contact_sample_weight), 1.0)
        self.base_weights = torch.as_tensor(weights, dtype=torch.double)
        self.contact_indices = np.flatnonzero(self.mask)
        self.contact_episode_ids = self.episode_ids[self.contact_indices]

    def __len__(self):
        total = self.mask.shape[0]
        if self.drop_last:
            return total // self.batch_size
        return (total + self.batch_size - 1) // self.batch_size

    def _sample_hard_negatives(self, base_indices):
        """Contact/transition steps from episodes not covering the base samples."""
        if self.num_hard == 0 or self.contact_indices.size == 0:
            return []
        base_episodes = np.unique(self.episode_ids[base_indices])
        candidates = self.contact_indices[
            ~np.isin(self.contact_episode_ids, base_episodes)
        ]
        if candidates.size == 0:  # single-episode dataset: fall back to any contact step
            candidates = self.contact_indices
        picks = torch.randint(
            0, candidates.size, (self.num_hard,), generator=self.generator
        ).numpy()
        return candidates[picks].tolist()

    def __iter__(self):
        for _ in range(len(self)):
            base_samples = torch.multinomial(
                self.base_weights,
                self.num_base,
                replacement=True,
                generator=self.generator,
            ).tolist()
            yield base_samples + self._sample_hard_negatives(np.asarray(base_samples))


def build_sampler(
    distances,
    contact_flags=None,
    episode_ids=None,
    *,
    batch_size,
    d_th=None,
    d_th_percentile=20.0,
    contact_sample_weight=4.0,
    hard_negative_ratio=0.25,
):
    """One-stop sampler factory.

    Args:
        distances: per-dataset-step representative distance, shape ``[N]``.
        contact_flags: optional per-step contact flags, shape ``[N]``.
        episode_ids: optional per-step episode ids, shape ``[N]``.
        batch_size: batch size used by :class:`HardNegativeBatchSampler`.
        d_th: distance threshold; ``None`` derives it from
            ``d_th_percentile`` of the distance distribution.
        contact_sample_weight: sampling weight of masked steps.
        hard_negative_ratio: fraction of each batch drawn from other
            episodes' contact regions (requires ``episode_ids``).
    Returns:
        (sampler, info_dict). ``sampler`` is a batch sampler when hard
        negatives are enabled, otherwise a plain index sampler.
    """
    if d_th is None:
        d_th = auto_distance_threshold(distances, d_th_percentile)
    mask = contact_transition_mask(distances, contact_flags, d_th, episode_ids)
    info = {"d_th": d_th, "num_contact_steps": int(mask.sum()), "num_steps": int(mask.size)}

    if episode_ids is not None and hard_negative_ratio > 0.0:
        sampler = HardNegativeBatchSampler(
            mask,
            episode_ids,
            batch_size,
            hard_negative_ratio=hard_negative_ratio,
            contact_sample_weight=contact_sample_weight,
        )
    else:
        sampler = ContactPrioritizedSampler(mask, contact_sample_weight)
    return sampler, info
