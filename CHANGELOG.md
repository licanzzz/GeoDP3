# Distribution changes — 2026-12-04

- Unified the distribution on the existing single-layer `policy/GeoDP3` structure. Updated README installation, training, checkpoint and evaluation paths.
- Corrected RoboTwin evaluation root discovery and passed the deployment YAML by absolute path; added a clear diagnostic when the external RoboTwin runner is absent.
- Corrected data-conversion root discovery to match the single-layer layout.
- Added Apache-2.0 LICENSE for GeoDP3-authored contributions, NOTICE, retained MIT/Apache-2.0/BSD-3-Clause license texts, component/source mapping and modification notices. Upstream terms remain in force for their own portions.
- Kept the simulation hyperparameters, model computation and dataset-budget behavior unchanged from the submitted source archive.

This is a source-distribution repair. No data, weights, results or logs were added, and no full CUDA training or simulator rollout was performed as part of this repair.
