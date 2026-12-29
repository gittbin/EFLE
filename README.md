# Shared-Geometry Pareto Codebooks for RIS-Assisted Movable-Antenna Downlinks

This source package implements EFLE and the comparison methods for synthetic and distance-dependent Rician channels. The simulator generates the channels from seeds. No downloads, external datasets, saved codebooks or prior experiment outputs are required after installing the dependencies.

## Getting started

Use Python 3.12 in a clean virtual environment. Run the following commands inside the extracted EFLE directory. The paper experiments use NumPy and pandas on CPU. No GPU is required.

```sh
python -m pip install -r requirements.txt
python test_core.py
python run.py smoke
```

The tests check exact subset selection, contextual hypervolume gains, analytic derivatives and the paired experimental design. The smoke run uses reduced profiles for all five experiment drivers, followed by projection and finite-difference checks. It writes to outputs/smoke. Keep Python assertions enabled.

## Full experiments

```sh
python run.py all --out outputs
```

This executes all studies in the order below and then runs the analysis. To run a single study, use its command name, for example `python run.py rician --out outputs`. Each study has a separate subdirectory. Use the same output root across commands. The v1 through v5 names identify experimental protocols.

| Command name | Study | Output directory |
| --- | --- | --- |
| sweep | SNR, quantization, load and propagation sweeps | v1_sweep |
| set-a | Synthetic placement and phase controls, set A | v2_full |
| robustness | Channel estimation errors and deployed performance | v2_robustness |
| sensitivity | Codebook capacity and placement range | v2_sensitivity |
| large | Independent 529-element check | v2_large |
| set-b | Synthetic baselines, timing and service curves, set B | v3_full |
| scaling | Four surface sizes at fixed load | v3_scaling |
| adaptive | Adaptive allocation, history replay, repeated optimizer seeds and Rician controls | v4_full |
| rician | Matched initialization, refinement, ablations, model charges, finite lattice, CSI drift and switching | v5_full |
| analyze | Projection, coverage decomposition, service at target rates and Jacobian verification | analysis |

Run set-b and scaling before adaptive to obtain the additional cross-study comparisons. If these inputs were absent, repeat adaptive after generating both. The driver reuses completed local jobs. The analyze command requires set-b and rician. Analysis reads codebooks directly from the output directories.

The default is one worker. Use this setting for timing comparisons. The launcher limits numerical libraries to one thread per worker. The optional `--workers` flag parallelizes independent jobs where supported. Set B and scaling always run serially. To resume, repeat a command with the same source, environment and output path. To make a fresh run, select an unused output root. Keep the full output directory, including the protocol and per-channel records, for verification.

## Reading the implementation

- `source/gate1_core.py` and `source/gate2_core.py` implement the simulator and codebook operations. The Rician model is in `source/twc_v4.py`.
- `source/capacity.py` implements exact subset selection and contextual gains. `source/sage.py` and `source/niche_es.py` supply search and initialization routines.
- `source/surrogate.py` implements the analytic channel and RZF derivatives. `source/lineage.py` implements evaluated edit masks and recombination.
- `source/twc_study.py`, `source/twc_v2.py` and `source/twc_v3.py` specify the synthetic protocols. The later protocols use `run_v4.py` and `run_v5.py` with their corresponding modules under `source/`.
- `diagnostics.py`, `analyze.py` and `jacobian_check.py` implement the additional numerical checks. The launcher is the supported entry point. Historical standalone plotting routines in helper modules are outside this workflow.

## Paired comparisons

For the direct EFLE versus DE–PG comparison, select group main, method de-lineage, baseline de-pg and model_cost 16 in v5_full/paired_details.csv. The paired summary is computed from the generated hypervolumes. It uses the median percentage gain relative to the baseline, strict channel wins and a percentile interval from 10,000 paired channel resamples. The initialization audit checks the common starting population and charge. The package contains no preset gains, intervals or win counts.

Each execution evaluates its own generated channel pairs. Preserve the outputs of independent runs in separate directories. The fixed seed schedule does not define an additional independent realization for a repeat on the same machine. For scaling, the 256-element case reuses the corresponding set B channels. Keep these observations separate when aggregating studies.
