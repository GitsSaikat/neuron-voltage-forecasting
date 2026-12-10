<p align="center"><img src="assets/banner.png" alt="Voltage forecast, trust gate and verification checks" width="100%"></p>

# A self-verifying recurrent system for single-neuron voltage forecasting and artifact screening

Code and notebooks for the paper submitted to *Expert Systems with Applications* (under review).

**Saikat Barua**<sup>1</sup>, **Raiyan Rahman**<sup>1,2</sup>, **Abul Kalam Al Azad**<sup>1,\*</sup>

<sup>1</sup> Department of Mathematics and Physics, North South University, Dhaka, Bangladesh<br>
<sup>2</sup> SpontAlign, Dhaka, Bangladesh<br>
<sup>\*</sup> Corresponding author and supervisor

The system forecasts a neuron's membrane voltage 0.1 ms ahead from the injected current, uses its own forecast error to flag recording artifacts at a chosen false-alarm rate, and runs four pass/fail checks before use to decide whether it should be trusted on a dataset.

It has three parts:

1. **Forecasting engine.** A recurrent network (GRU by default; LSTM, RNN, Stabilized RNN, TCN and MLP are also included) reads a 5 ms window of voltage and current and predicts the next sample.
2. **Trust gate.** The one-step and 1 ms-ahead residuals, max-pooled over 1 ms, are scored against a conformal threshold calibrated on clean validation recordings. Samples above the threshold are flagged.
3. **Verification protocol.** Four checks with fixed thresholds: gain over a linear ARX model, error outside vs inside the training current range, the gate's margin over the best classic detector, and false alarms on clean data. The system is approved for a dataset only if all four pass, and otherwise it reports which check failed.

## Main results

| Dataset | Kind | Cells / patterns |
|---|---|---|
| Izhikevich | simulator | 7 firing patterns |
| AdEx | simulator | 6 firing patterns |
| Allen Cell Types (mouse V1) | patch-clamp recordings | 16 cells, 8 Cre lines |
| Mouse motor cortex Patch-seq | patch-clamp recordings | 14 cells, 7 families |

- The learned engine's one-step error is 2.3 to 5.9 times lower than a linear ARX model on all four datasets.
- The trust gate detects artifacts better than four standard detectors on every dataset (AUROC 0.80 to 0.83 against 0.61 to 0.77) and keeps false alarms near the 1% target.
- Fine-tuned engines forecast spike times 2 to 3 ms ahead on three of the four datasets, where simple baselines are at chance.
- The checks approve the system on one simulator and one recorded dataset and name the failing check elsewhere.
- Missing spikes and long free-running (closed-loop) forecasts are reported as limitations.

All test currents are held out from training (split by current amplitude), every model is trained with five seeds, and recorded data are resampled causally so no future sample leaks into a window.

## Repository layout

```
notebooks/            Seven ready-to-run Kaggle notebooks (outputs cleared)
  nb1_corrective_measures.ipynb       Izhikevich benchmark: held-out currents, 5 seeds, baselines, noise sweeps, efficiency
  nb2_framing_experiments.ipynb       Trust gate, conformal calibration, verification protocol, Allen recordings
  nb3_faithfulness.ipynb              Noisy-input fine tuning and forecast horizon benchmark (0.1 to 50 ms)
  nb4_generality_adex.ipynb           Second simulator: AdEx (Naud et al. 2008 firing patterns)
  nb5_generality_motor_cortex.ipynb   Second recorded dataset: mouse M1 Patch-seq (Scala et al. 2021)
  nb6_allen_causal.ipynb              Allen rerun on causally resampled data
  nb7_faithfulness.ipynb              Seed ensembles, short-rollout fine tuning, simulator ceiling
src/kaggle/code/      Shared library (spikelab.py), job modules and builders for NB1 to NB3
src/generality/code/  Job modules and builders for NB4 to NB7 (they embed src/kaggle/code)
data_prep/            Scripts that turn the public NWB files into the compact datasets the notebooks read
  metadata/           Cell, sweep and split lists for the Allen and M1 datasets
assets/               README banner
```

The notebooks are generated from the builders, so edit the `.py` files and rebuild rather than editing the notebooks by hand:

```bash
cd src/kaggle/code
python build_nb1.py ../../../notebooks/nb1_corrective_measures.ipynb   # same for build_nb2.py, build_nb3.py
cd ../../generality/code
python build_gen.py adex  ../../../notebooks/nb4_generality_adex.ipynb  # also: m1, allen
python build_nb7.py       ../../../notebooks/nb7_faithfulness.ipynb
```

## Running

Each notebook targets a Kaggle GPU session (T4 or P100, 12 h limit), and also runs locally (outputs go to `./work`).

1. Attach the dataset the notebook asks for (see Data below). NB1 and NB4 need none: they simulate their data.
2. Run once with `SMOKE = True` (about 10 minutes) to check the setup.
3. Set `SMOKE = False` and run all. Jobs checkpoint as they finish, so a stopped run resumes where it left off.
4. The last cell zips every table (CSV and LaTeX), figure (PNG and PDF) and run file.

Run order: NB1, then NB2 and NB3 (they reuse NB1 weights), then NB4 to NB6, then NB7 (it needs NB6). A full run takes up to about 8.5 h.

Tested with Python 3.13, PyTorch 2.11, NumPy 2.1, pandas 2.3, SciPy, scikit-learn, matplotlib and h5py (see `requirements.txt`). Brian2 is optional and only used in NB1 to cross-check the Izhikevich simulator.

## Data

The recorded data are public and not redistributed here.

- **Allen Cell Types Database** (mouse visual cortex, long-square sweeps): 16 cells, two per Cre line. Download the NWB files from the Allen Institute, then run `data_prep/allen_prep.py` and `data_prep/allen_prep_causal.py`. The cell and sweep list is in `data_prep/metadata/allen_meta.json`.
- **Mouse motor cortex Patch-seq** (Scala et al. 2021, DANDI:000008, CC BY 4.0): 14 cells, two per transcriptomic family. Download the NWB files from the DANDI archive, then run `data_prep/m1_prep.py` with `data_prep/metadata/m1_chosen.json`. `m1_scan.py` and `m1_pick.py` reproduce the cell choice.

The simulated datasets (Izhikevich and AdEx) are generated inside the notebooks.

## Citation

Citation details will be added once the paper is accepted.

## Contributions

- **Saikat Barua:** led the work: method, code, experiments, analysis and writing.
- **Raiyan Rahman:** ideation and support for the experiment loop.
- **Abul Kalam Al Azad:** funding, supervision and validation.

## License

Released under the [MIT License](LICENSE).
