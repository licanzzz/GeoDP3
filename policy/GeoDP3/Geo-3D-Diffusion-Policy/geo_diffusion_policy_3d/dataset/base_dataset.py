# Modified for the GeoDP3 distribution (2026): integration and/or attribution notices.
# Original upstream copyright and license terms are retained; see NOTICE and THIRD_PARTY_NOTICES.md.
from typing import Dict

import torch
import torch.nn
from geo_diffusion_policy_3d.model.common.normalizer import LinearNormalizer


class BaseDataset(torch.utils.data.Dataset):

    def get_validation_dataset(self) -> "BaseDataset":
        # return an empty dataset by default
        return BaseDataset()

    def get_normalizer(self, **kwargs) -> LinearNormalizer:
        raise NotImplementedError()

    def get_all_actions(self) -> torch.Tensor:
        raise NotImplementedError()

    def __len__(self) -> int:
        return 0

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        output:
            obs:
                key: T, *
            action: T, Da
        """
        raise NotImplementedError()
