# GeoDP3

Source-only preparation for **GeoDP3: State-Related Geometric Perception for a Fast and Compact 3D Diffusion Policy in Robotic Manipulation**.

This package contains the complete point-cloud policy (LGA, SQA, shared-weight bidirectional MambaDiM, latent temporal differences and weighted action-step loss), the Adroit/MetaWorld training workspace, the RoboTwin training workspace, dataset readers, data conversion code, and evaluation adapters. It contains **no datasets, pretrained weights, experiment results or logs**. Baseline policies, ablation configurations, heatmap pipelines and benchmark assets are excluded.

**Release status:** simulation-only code with defaults aligned to the supplied camera-ready manuscript and technical appendix. GeoDP3-authored code and modifications are distributed under Apache-2.0; retained upstream components keep their original licenses. See [REPRODUCTION_NOTES.md](REPRODUCTION_NOTES.md) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). A full CUDA training run and simulator rollout have not been validated in this preparation.

## Layout

```text
policy/GeoDP3/
  __init__.py                     RoboTwin import entry
  deploy_policy.py                RoboTwin observation/action adapter
  deploy_policy.yml
  eval.sh
  scripts/process_data.py         HDF5 episodes to Zarr (no data included)
  scripts/train_main.sh           common training launcher
  Geo-3D-Diffusion-Policy/
    train.py                      Adroit / MetaWorld workspace
    train1.py                     RoboTwin workspace
    evaluate.py                   explicit-checkpoint benchmark evaluation
    dp3_policy.py                 RoboTwin policy loader
    setup.py
    geo_diffusion_policy_3d/
      policy/geo_dp3.py
      model/vision/pointnet_extractor.py
      model/diffusion/diffusion_mixer.py
      config/                     full-method and task configurations
      dataset/                    readers, not datasets
      env/                        simulation observation wrappers
      env_runner/                 rollout and observation-window code
LICENSE                           Apache License 2.0
NOTICE                            project and upstream attribution
licenses/                         retained upstream license texts
```

## Environment

The supplied environment was Linux, Python 3.10, PyTorch `2.6.0+cu124`, torchvision `0.21.0+cu124`, Mamba SSM `2.3.1`, and causal-conv1d `1.6.1`. Use a compatible Linux/CUDA system. The requirements are extracted from that environment, not a newly validated lock file. Install PyTorch and torchvision matching your CUDA runtime first, followed by:

```bash
pip install -r requirements.txt
pip install --no-build-isolation -r requirements-cuda.txt
pip install -e policy/GeoDP3/Geo-3D-Diffusion-Policy
```

Simulator rollouts additionally require the benchmark backends used by the source:

- RoboTwin 2.0, SAPIEN, task configurations and separately obtained assets.
- Legacy Gym 0.21, MuJoCo 2.1 / mujoco-py, the MetaWorld V2 backend, and Adroit `mj_envs` / `mjrl` for Adroit/MetaWorld. These are external dependencies; newer Gymnasium/MetaWorld APIs are not drop-in replacements.
- PyTorch3D for point-cloud sampling and Open3D for point-cloud generation.

The original environment exports do not identify immutable revisions for the local benchmark forks. Use the benchmark versions matching your experiments; this package does not claim a fully pinned simulator environment.

## Datasets

Prepare your own demonstrations. Set an **absolute** dataset directory:

```bash
export GEODP3_DATA_DIR=/absolute/path/to/your/datasets
```

Adroit/MetaWorld configurations expect `<task_config_name>_expert.zarr`, for example `adroit_door_expert.zarr` or `metaworld_basketball_expert.zarr`. RoboTwin expects `<task>-<setting>-<num_demos>.zarr`, for example `beat_block_hammer-pointcloud1024-50.zarr`.

The demonstration budget is **50 on RoboTwin** and **10 on Adroit/MetaWorld**. The readers restrict the replay buffer to the first 50 or 10 episodes **before** splitting and fitting normalization statistics; extra episodes in a larger store are excluded. A smaller store raises an error. The existing `val_ratio=0.02` is retained: the configured split uses 49/1 training/validation episodes on RoboTwin and 9/1 on Adroit/MetaWorld. Thus 50/10 is the total demonstration budget, including validation; the paper does not specify a different split. Both readers and the launcher use the selected training seed. See [HYPERPARAMETERS.md](HYPERPARAMETERS.md).

Each Zarr store contains `data/state`, `data/action`, `data/point_cloud` and `meta/episode_ends`. The dataset readers map `state` to `obs.agent_pos`. Action dimensions and point counts are specified by each task configuration. Dataset readers and normalizer code are included because training and inference need them; the stores themselves are excluded.

For RoboTwin, copy `policy/GeoDP3` into your RoboTwin checkout's `policy/` directory. From the RoboTwin repository root, convert your locally held HDF5 demonstrations:

```bash
python policy/GeoDP3/scripts/process_data.py beat_block_hammer pointcloud1024 50
export GEODP3_DATA_DIR="$PWD/policy/GeoDP3/data"
```

The converter reads `data/<task>/<setting>/data/episodeN.hdf5` in that checkout. It refuses to overwrite an existing output store.

## Training

From this package root (or your RoboTwin checkout root after copying the policy):

```bash
bash policy/GeoDP3/scripts/train_main.sh adroit adroit_door 0 0
bash policy/GeoDP3/scripts/train_main.sh metaworld metaworld_basketball 0 0
bash policy/GeoDP3/scripts/train_main.sh robotwin beat_block_hammer 0 0
```

The positional arguments are benchmark, task, training seed and GPU index. Additional Hydra overrides can follow. The default batch size is 128 for all three benchmarks. Adroit/MetaWorld paper evaluations use training seeds 0, 1 and 2; repeat the command for each seed. The RoboTwin example uses seed 0; use seeds 0, 1 and 2 for the checkpoint-seed protocol in the latency evaluation.

The launcher uses offline logging. Outputs and new checkpoints generated by users remain local and are ignored by Git. Adroit/MetaWorld use training-time rollouts; RoboTwin training selects the best validation-loss checkpoint and evaluates through the external RoboTwin runner. Preserve these distinct protocols when reproducing results.

## Evaluation

For Adroit/MetaWorld, supply your own checkpoint explicitly. Run from `policy/GeoDP3`:

```bash
python Geo-3D-Diffusion-Policy/evaluate.py --config-name=geo_dp3_adroit \
  task=adroit_door training.seed=0 +checkpoint_path=/absolute/path/to/checkpoint.ckpt
python Geo-3D-Diffusion-Policy/evaluate.py --config-name=geo_dp3_metaworld \
  task=metaworld_basketball training.seed=0 +checkpoint_path=/absolute/path/to/checkpoint.ckpt
```

For RoboTwin, place your checkpoint at `policy/GeoDP3/checkpoints/<task>-<setting>-<num_demos>_<seed>/best.ckpt` and invoke the adapter inside the RoboTwin checkout:

```bash
bash policy/GeoDP3/eval.sh beat_block_hammer pointcloud1024 pointcloud1024 50 0 0
```

The arguments are task, RoboTwin task configuration, checkpoint setting, demonstration count, seed and GPU index. The matching task configuration must enable point clouds and provide the observation dimensions in `config/task/demo_task.yaml`. The external RoboTwin runner controls episode counts and scene randomization. No checkpoint is distributed here.

## Attribution and license

GeoDP3-authored code and modifications are distributed under the **Apache License 2.0**; see [LICENSE](LICENSE). Retained upstream portions remain subject to their original MIT, Apache-2.0 or BSD-3-Clause terms. Keep [NOTICE](NOTICE), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), and the [upstream license texts](licenses/) when redistributing this package.

The implementation builds on [PocketDP3](https://github.com/jhz1192/PocketDP3), [3D Diffusion Policy](https://github.com/YanjieZe/3D-Diffusion-Policy), [Diffusion Policy](https://github.com/real-stanford/diffusion_policy), and [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin). Retained simulation utilities also acknowledge VRL3, RRL, mj_pc and SciPy; file-level scope and source links are listed in the third-party notices. These acknowledgments do not imply upstream endorsement.

No data, trained weights or experiment results are covered by this source release, because none are distributed. Separately installed dependencies and benchmark assets retain their own licenses.
