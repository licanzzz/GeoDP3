# Modified for the GeoDP3 distribution (2026): integration and/or attribution notices.
# Original upstream copyright and license terms are retained; see NOTICE and THIRD_PARTY_NOTICES.md.
from typing import Dict
import torch
import torch.nn as nn
from geo_diffusion_policy_3d.model.common.module_attr_mixin import ModuleAttrMixin
from geo_diffusion_policy_3d.model.common.normalizer import LinearNormalizer


class BasePolicy(ModuleAttrMixin):
    # init accepts keyword argument shape_meta, see config/task/*_image.yaml

    def predict_action(self, obs_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        obs_dict:
            str: B,To,*
        return: B,Ta,Da
        """
        raise NotImplementedError()

    # reset state for stateful policies
    def reset(self):
        pass

    # ========== training ===========
    # no standard training interface except setting normalizer
    def set_normalizer(self, normalizer: LinearNormalizer):
        raise NotImplementedError()
