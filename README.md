<p align="center"><img src="assets/banner.png" alt="Voltage forecast, trust gate and verification checks" width="100%"></p>

# Recurrent neural networks for single-neuron voltage forecasting, artifact detection and spike prediction

Code and notebooks for the paper submitted to *Neurocomputing*.

**Saikat Barua**<sup>1</sup>, **Raiyan Rahman**<sup>1,2</sup>, **Abul Kalam Al Azad**<sup>1,\*</sup>

<sup>1</sup> Department of Mathematics and Physics, North South University, Dhaka, Bangladesh<br>
<sup>2</sup> Department of Computer Science, North Carolina State University, Raleigh, NC, USA<br>
<sup>\*</sup> Corresponding author

Recurrent networks can predict the next sample of a neuron's membrane voltage with very low error. This repository tests what that one-step accuracy can be used for: screening recordings for artifacts, predicting spikes a few milliseconds ahead, and generating a spike train without the recorded voltage. It supports the first two uses, but not the third.

The workflow has three parts:

1. **Forecasting engine.** A network (GRU by default; LSTM, RNN, Stabilized RNN, TCN and MLP are also included) reads a 5 ms window of voltage and injected current and predicts the next sample, 0.1 ms ahead.
2. **Trust gate.** The forecast error, max-pooled over 1 ms, is compared with a conformal threshold calibrated on clean validation recordings. Samples above the threshold are flagged.
3. **Pre-use checks.** Four checks with fixed thresholds decide whether a network is approved for artifact screening on a dataset: gain over a linear ARX model, error outside vs inside the training current range, the gate's margin over the best classical detector, and false alarms on clean data. If a check fails, it is named.

## Main results

| Dataset | Kind | Cells / patterns |
|---|---|---|
| Izhikevich | simulator | 7 firing patterns |
| AdEx | simulator | 6 firing patterns |
| Allen Cell Types (mouse visual cortex) | patch-clamp recordings | 16 cells, 8 Cre lines |
| Mouse motor cortex Patch-seq | patch-clamp recordings | 14 cells, 7 families |

- **One-step forecasting:** the GRU is 2.3 to 5.9 times more accurate than a linear ARX model on all four datasets.
- **Artifact screening:** the best network on each dataset detects artifacts with an AUROC of 0.80 to 0.83, against 0.61 to 0.77 for the best classical detector.
- **Spike prediction:** after fine tuning, the GRU anticipates spikes 2 to 3 ms ahead on three of the four datasets.
- **Free running:** when networks run on their own predictions, spike coincidence is at most 0.07 for every network and training remedy. Low one-step error is not evidence that a network can generate a spike train on its own.
- **Pre-use checks:** the GRU is approved on one simulator and one recorded dataset, and declined on the other two with the failed check named.

All test currents are held out from training (split by current amplitude), every network is trained with five seeds, and recorded data are resampled causally so no future sample leaks into a window.

## Repository layout

```
notebooks/            Seven ready-to-run Kaggle notebooks (outputs cleared)
  nb1_corrective_measures.ipynb       Izhikevich benchmark: held-out currents, 5 seeds, baselines, noise sweeps, efficiency
  nb2_framing_experiments.ipynb       Trust gate, conformal calibration, pre-use checks, ablations
  nb3_faithfulness.ipynb              Noisy-input fine tuning and forecast horizon benchmark (0.1 to 50 ms)
  nb4_generality_adex.ipynb           Second simulator: AdEx (Naud et al. 2008 firing patterns)
  nb5_generality_motor_cortex.ipynb   Mouse motor cortex Patch-seq recordings (Scala et al. 2021)
  nb6_allen_causal.ipynb              Allen recordings, causally resampled (replaces the Allen parts of NB2 and NB3)
  nb7_faithfulness.ipynb              Seed ensembles, short-rollout fine tuning, simulator perturbation test
src/kaggle/code/      Shared library (spikelab.py), job modules and builders for NB1 to NB3
src/generality/code/  Job modules and builders for NB4 to NB7 (they embed src/kaggle/code)
data_prep/            Scripts that turn the public NWB files into the compact datasets the notebooks read
  metadata/           Cell, sweep and split lists for the Allen and motor cortex datasets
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

```bash
git clone https://github.com/GitsSaikat/neuron-voltage-forecasting.git
cd neuron-voltage-forecasting
pip install -r requirements.txt
```

Each notebook targets a Kaggle GPU session (T4 or P100, 12 h limit), and also runs locally (inputs are read from `./input`, outputs go to `./work`).

1. Attach the dataset the notebook asks for (see Data below). NB1 and NB4 need none: they simulate their data.
2. Run once with `SMOKE = True` (about 10 minutes) to check the setup.
3. Set `SMOKE = False` and run all. Jobs checkpoint as they finish, so a stopped run resumes where it left off.
4. The last cell zips every table (CSV and LaTeX), figure (PNG and PDF) and run file.

Run order: NB1, then NB2, then NB3 (they reuse earlier weights), then NB4 to NB6, then NB7 (it needs NB1 and NB3 to NB6). A full run takes up to about 8.5 h.

Tested with Python 3.13, PyTorch 2.11, NumPy 2.1, pandas 2.3, SciPy, scikit-learn, matplotlib and h5py (see `requirements.txt`). Brian2 is optional and only used in NB1 to cross-check the Izhikevich simulator.

## Data

The recorded data are public and not redistributed here.

- **Allen Cell Types Database** (mouse visual cortex, long-square sweeps): 16 cells, two per Cre line. Download the NWB files of the cells listed in `data_prep/metadata/allen_meta.json` from the Allen Institute, name them `<specimen_id>.nwb`, then run:

  ```bash
  python data_prep/allen_prep_causal.py data_prep/metadata/allen_meta.json NWB_DIR OUT_DIR
  ```

  `allen_prep.py` is the earlier version with a zero-phase filter, kept for reference.
- **Mouse motor cortex Patch-seq** (Scala et al. 2021, DANDI:000008, CC BY 4.0): 14 cells, two per transcriptomic family. Download the NWB files from the DANDI archive, then run:

  ```bash
  python data_prep/m1_prep.py NWB_DIR data_prep/metadata/m1_chosen.json OUT_DIR
  ```

  `m1_scan.py` and `m1_pick.py` reproduce the cell choice.

The simulated datasets (Izhikevich and AdEx) are generated inside the notebooks.

## Citation

```bibtex
@unpublished{barua2026recurrent,
  title  = {Recurrent neural networks for single-neuron voltage forecasting, artifact detection and spike prediction},
  author = {Barua, Saikat and Rahman, Raiyan and {Al Azad}, Abul Kalam},
  year   = {2026},
  note   = {Submitted to Neurocomputing}
}
```

## Contributions

- **Saikat Barua:** led the work: method, code, experiments, analysis and writing.
- **Raiyan Rahman:** ideation and support for the experiment loop.
- **Abul Kalam Al Azad:** funding, supervision and validation.

## Funding

North South University CTRG grant CTRG-24-SEPS-03, 2024–2025.

## License

Released under the [MIT License](LICENSE).
