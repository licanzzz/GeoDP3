# Reproduction status

This package contains only the complete simulation method and its RoboTwin, Adroit and MetaWorld interfaces. Default hyperparameters are aligned to the supplied camera-ready manuscript and technical appendix; see [HYPERPARAMETERS.md](HYPERPARAMETERS.md).

Changes relative to the supplied experiment tree:

- RoboTwin training and validation batch sizes changed from 64 to 128.
- Dataset budgets are bound to `expert_data_num` (50 on RoboTwin, 10 on Adroit/MetaWorld), replacing the old 90-episode cap. Replay buffers are restricted before splitting and normalization. The existing 2% validation setting, with at least one held-out episode, is documented explicitly.
- Dataset split seeds now follow `training.seed`; default seed is 0. Adroit/MetaWorld reporting uses seeds 0, 1 and 2.
- Checkpoint saving is enabled at benchmark evaluation intervals and at the last training epoch. No extra training-time rollout is added. The last checkpoint is saved even when that epoch has no success score for top-k selection.
- Removed the unused non-Adroit Franka wrapper and its import. Only simulation observation and rollout adapters remain.
- Kept portable dataset paths, offline logging, the corrected RoboTwin loader and MetaWorld identifiers, and the explicit-checkpoint evaluation interface from the initial preparation.
- Baselines, ablation configurations, datasets, weights, experiment results, logs, binary backends and benchmark assets are excluded.

The complete policy's encoder, denoiser, temporal-difference condition, diffusion sampling and weighted loss mathematics are unchanged. Dataset-budget enforcement and checkpoint scheduling are explicit packaging changes and should not be mistaken for evidence about the original private runs.

The supplied paper does not state every operational setting (for example the validation split). Such settings are documented as retained implementation choices, rather than presented as paper-specified values. Exact original-run equivalence is not asserted. Full Linux/CUDA/Mamba training and simulator rollout have not been run during packaging. License texts and upstream attributions are included in [LICENSE](LICENSE), [NOTICE](NOTICE), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and `licenses/`.
