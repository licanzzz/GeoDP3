# Simulation hyperparameters

Defaults are aligned to the supplied `CameraReady2027.tex` (Experimental Settings) and `TechnicalAppendix_DRAFT.tex` (Detailed Simulation Experiment Settings / Architecture and Implementation Details). This is configuration alignment, not a claim that the newly packaged defaults have been rerun to reproduce reported numbers.

| Hyperparameter | RoboTwin 2.0 | Adroit | MetaWorld |
|---|---:|---:|---:|
| Total demonstration budget | 50 | 10 | 10 |
| Batch size (train / validation) | 128 | 128 | 128 |
| Training epochs | 600 | 3000 | 3000 |
| Optimizer | AdamW | AdamW | AdamW |
| Learning rate | 0.0001 | 0.0001 | 0.0001 |
| Weight decay | 0.000001 | 0.00000001 | 0.00000001 |
| Adam betas | (0.95, 0.999) | (0.95, 0.999) | (0.95, 0.999) |
| Learning-rate schedule / warm-up | cosine / 500 | cosine / 500 | cosine / 500 |
| Observation steps | 2 | 2 | 2 |
| Prediction horizon | 16 | 8 | 8 |
| Executed action steps | 15 | 6 | 6 |
| Point count | 1024 | 512 | 512 |
| Encoder point-feature dimension | 128 | 128 | 128 |
| Encoder aggregation stages | 4 | 4 | 4 |
| LGA stage / neighbors / hidden dimension | 0 / 16 / 64 | 0 / 16 / 64 | 0 / 16 / 64 |
| SQA stage | 1 | 0 | 0 |
| SQA heads / dimension | 4 / 128 | 4 / 128 | 4 / 128 |
| SQA maximum residual scale / initial logit | 0.05 / -3 | 0.08 / -3 | 0.08 / -3 |
| MambaDiM blocks / hidden dimension | 4 / 128 | 4 / 128 | 4 / 128 |
| Mamba state / convolution / expansion | 16 / 4 / 2 | 16 / 4 / 2 | 16 / 4 / 2 |
| Feed-forward expansion / dropout | 4 / 0 | 4 / 0 | 4 / 0 |
| Diffusion training steps / inference calls | 100 / 2 | 100 / 2 | 100 / 2 |
| Reverse scheduler / eta | DDIM / 0 | DDIM / 0 | DDIM / 0 |
| Prediction / beta schedule | sample / squared cosine | sample / squared cosine | sample / squared cosine |
| Reverse call timesteps | (50, 0) | (50, 0) | (50, 0) |
| Training timestep distribution | Beta(0.5, 0.5) | Beta(0.5, 0.5) | Beta(0.5, 0.5) |
| Action-step loss weights | linear 1 to 5 | linear 1 to 5 | linear 1 to 5 |
| Default training seed | 0 | 0 | 0 |
| Adroit/MetaWorld reporting seeds | — | 0, 1, 2 | 0, 1, 2 |
| Evaluation episodes per benchmark rollout | external RoboTwin runner: 100 | 20 | 20 |
| Training evaluation interval | external evaluation | 200 epochs | 200 epochs |

The 128-dimensional encoder entry is the point-feature dimension; concatenating the 64-dimensional state MLP gives a 192-dimensional observation embedding in this implementation. Data split, worker count, clipping, EMA and other implementation values not newly specified by the manuscript are retained from the supplied source. The total demonstration budget includes the retained validation split (49/1 or 9/1), and no additional demonstrations enter normalization statistics.

RoboTwin episode counts and scene randomization belong to its separately installed benchmark runner. Configure that runner for 100 randomized test-scene episodes; this policy package does not vendor or replace the benchmark runner.
