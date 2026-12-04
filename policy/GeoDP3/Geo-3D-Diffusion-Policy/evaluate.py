# Modified for the GeoDP3 distribution (2026): integration and/or attribution notices.
# Original upstream copyright and license terms are retained; see NOTICE and THIRD_PARTY_NOTICES.md.
"""Evaluate an explicitly supplied Adroit/MetaWorld checkpoint."""
from pathlib import Path
import hydra
from omegaconf import OmegaConf
from train import TrainDP3Workspace

@hydra.main(version_base="1.2", config_path="geo_diffusion_policy_3d/config")
def main(cfg):
    path = Path(cfg.checkpoint_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    workspace = TrainDP3Workspace(cfg)
    workspace.load_checkpoint(path=path)
    policy = workspace.ema_model if cfg.training.use_ema else workspace.model
    policy.to(cfg.training.device).eval()
    runner = hydra.utils.instantiate(cfg.task.env_runner, output_dir=workspace.output_dir)
    print(runner.run(policy))

if __name__ == "__main__":
    main()
