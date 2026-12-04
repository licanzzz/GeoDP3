# Third-party notices

GeoDP3-authored contributions and modifications use Apache-2.0 ([LICENSE](LICENSE)). This project-level grant does not replace the licenses of retained upstream portions. Original inline copyright notices are retained. [NOTICE](NOTICE) records attribution, and `licenses/` includes full upstream license texts.

Paths below are relative to `policy/GeoDP3/Geo-3D-Diffusion-Policy/geo_diffusion_policy_3d/`, except where indicated. Upstream code has been adapted; listing a source does not claim every line of a derived file originated there.

| Component | Retained/adapted scope | License / included text | Primary source |
|---|---|---|---|
| PocketDP3 | policy/mixer and training scaffold; RoboTwin policy integration | Apache-2.0, declared in upstream README; [text](LICENSE) | [repository and declaration](https://github.com/jhz1192/PocketDP3#license) |
| 3D Diffusion Policy | common utilities, normalizers, dataset/runner scaffolds and point-cloud policy foundation | MIT; [text](licenses/DP3-MIT.txt) | [license](https://github.com/YanjieZe/3D-Diffusion-Policy/blob/master/LICENSE) |
| Diffusion Policy | upstream basis of replay buffer, sampler, normalization, EMA and training utilities, retained via DP3 | MIT; [text](licenses/DiffusionPolicy-MIT.txt) | [license](https://github.com/real-stanford/diffusion_policy/blob/main/LICENSE) |
| RoboTwin | `policy/GeoDP3/` deployment/data-conversion interfaces | MIT; [text](licenses/RoboTwin-MIT.txt) | [license](https://github.com/RoboTwin-Platform/RoboTwin/blob/main/LICENSE) |
| VRL3 | `env/adroit/adroit.py` and its retained Microsoft notice | MIT; [text](licenses/VRL3-MIT.txt) | [license](https://github.com/microsoft/VRL3/blob/main/LICENSE) |
| RRL | `env/adroit/rrl_local/rrl_encoder.py`, `rrl_multicam.py` | Apache-2.0; [text](licenses/RRL-Apache-2.0.txt) | [license](https://github.com/facebookresearch/RRL/blob/main/LICENSE) |
| mj_pc | `gym_util/mujoco_point_cloud.py` PointCloudGenerator foundation | BSD-3-Clause; [text](licenses/mj_pc-BSD-3-Clause.txt) | [license](https://github.com/mattcorsaro1/mj_pc/blob/main/LICENSE) |
| SciPy | quaternion-to-matrix utility in `gym_util/mujoco_point_cloud.py`, whose source comment cites SciPy v1.3.0 | BSD-3-Clause; [text](licenses/SciPy-BSD-3-Clause.txt) | [referenced-version license](https://github.com/scipy/scipy/blob/v1.3.0/LICENSE.txt) |

PocketDP3's inspected public tree does not contain a standalone LICENSE/NOTICE file; the Apache-2.0 declaration is in its README. This package records that distinction rather than representing a missing upstream file as fetched evidence. The license text supplied here is the standard Apache-2.0 text, also included verbatim from RRL's LICENSE. Source URLs, content blob hashes and the inspected PocketDP3 tree hash are recorded in [licenses/SOURCES.json](licenses/SOURCES.json); they document license checks, not the revisions used for the original experiments.

Derived source files carry modification notices. Such notices describe the GeoDP3 distribution and do not remove upstream ownership or attribution. Baseline policies, benchmark engines, third-party source trees, assets, data, weights and results are not bundled. Dependencies installed separately retain their respective licenses; importing a dependency does not make it part of the project's Apache-2.0 grant.
