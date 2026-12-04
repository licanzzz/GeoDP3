# Modified for the GeoDP3 distribution (2026): integration and/or attribution notices.
# Original upstream copyright and license terms are retained; see NOTICE and THIRD_PARTY_NOTICES.md.
"""Enforce the demonstration budget before validation and normalization."""
from geo_diffusion_policy_3d.common.replay_buffer import ReplayBuffer

def restrict_episode_budget(replay_buffer, max_episodes):
    if max_episodes is None:
        return replay_buffer
    budget = int(max_episodes)
    if budget < 2:
        raise ValueError("At least two demonstrations are required for the configured train/validation split.")
    if replay_buffer.n_episodes < budget:
        raise ValueError(f"Requested {budget} demonstrations, but the store contains {replay_buffer.n_episodes}.")
    # The prepared stores use episode order; only the first budget episodes count.
    ends = replay_buffer.episode_ends[:budget].copy()
    stop = int(ends[-1])
    return ReplayBuffer(root={
        "data": {key: value[:stop] for key, value in replay_buffer.items()},
        "meta": {"episode_ends": ends},
    })
