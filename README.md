# Client-server Alzheimer's staging from structural MRI, tested across datasets

Code for *An End-to-End Client-Server System for Three-Class Alzheimer's Staging from
Structural MRI with Automatic Cleaning, Content-Based View Detection and Uncertainty
Gating*. Models are trained on ADNI and the running system is tested on held-out ADNI,
OASIS-1, OASIS-3 and Kaggle images, with MambAD alone or with a weighted ensemble of
MambAD, ConvNeXt and CoAtNet.

**Research code only. It is not a medical device, it has not been clinically validated
and it must not be used for diagnosis or care decisions.** No human participants were
involved; all data are publicly available, de-identified research datasets.

The label scheme is CDR 0 -> CN, CDR 0.5 -> MCI, CDR >= 1 -> AD (ADNI uses its own
clinical diagnosis). The OASIS-1 test in the paper is binary: CDR 0 against CDR above 0.

## Data

The image data cannot be redistributed here. ADNI is available to registered researchers
through the LONI IDA (adni.loni.usc.edu), OASIS-1 and OASIS-3 through the OASIS project
(oasis-brains.org) and the Kaggle collection through kaggle.com, each under its own terms.
`data/oasis_test_subjects.csv` lists the OASIS subjects of the test sets and the label used
for each. Trained weights are not distributed.

## Pipeline

| Step | Script | Purpose |
|---|---|---|
| 1 | `training/clean_mri.py` | Clean raw volumes (bias correction and, optionally, registration and skull-stripping). |
| 2 | `training/extract_planes.py` | Cut axial, coronal and sagittal slice sets from cleaned volumes. |
| 3 | `training/train_classifiers.py` | Train MambAD, ConvNeXt and CoAtNet for each plane (single GPU). |
| 4 | `training/train_view_classifier.py` | Train ViewNet, the plane classifier. |
| 5 | `server/app.py` | The web server and client page. |
| 6 | `evaluation/score_sets.py` | Send test sets to the running server and keep every probability (`--rotate` for the rotation check). |
| 7 | `evaluation/synthetic_inputs.py` | Send generated pictures that contain no brain. |
| 8 | `analysis/metrics.py` | Metrics and bootstrap intervals. |
| 9 | `analysis/make_result_figures.py` | Result figures. |
| - | `analysis/make_diagrams.py` | Block diagrams. |
| - | `evaluation/batch_eval.py`, `evaluation/run_cohort_tests.py` | Quick accuracy summary of labelled folders. |
| - | `firmware/` | Arduino sketches for the two alert stations (not built in hardware). |

## Run the server

```
pip install -r requirements.txt
cd server
python app.py
```

Open <http://127.0.0.1:5000>. Put checkpoints named `ckpt_<model>_<cohort>_<plane>.pt`
(and the optional `view_classifier.pt`) in `checkpoints/`. Without them the server starts
in DEMO mode with clearly labelled placeholder predictions. Set `AD_MAMBAD_ONLY=1` to score
with MambAD alone; the default is the ensemble. Other settings are in `server/config.py`,
with the environment variables `AD_CKPT_DIR`, `AD_COHORT`, `AD_HOST`, `AD_PORT`,
`AD_MEGA1` and `AD_MEGA2`.

| Route | Method | Purpose |
|---|---|---|
| `/` | GET | Web page |
| `/health` | GET | Mode, model and serial status |
| `/predict` | POST | Multipart field `image`; returns the stage, probabilities, plane, gate decision, cleaning record, station state and previews as JSON |

The server listens on the local machine only. It is a development server without
authentication or encryption.

## Reproduce the tables and figures

```
cd evaluation
python score_sets.py --mode mambad --set adni_test=<folder> --set oasis1=<folder> --set oasis3_stripped=<folder> --set oasis3_unstripped=<folder> --set kaggle=<folder>
python ../analysis/metrics.py results
python ../analysis/make_result_figures.py results
```

Each folder holds `CN/`, `MCI/` and `AD/` sub-folders of slices. Run once per mode, and
again with `--rotate`, before the metrics step. Figures need `matplotlib`.

## Known limitations

* `extract_planes.py` writes slices in array order by default. With RAS volumes the head
  lies on its side, while uploads are usually upright. The checkpoints reported in the paper
  were trained this way; use `--upright` when training new ones.
* Plane detection is a tuned heuristic and the confidence gate is not a trained
  out-of-distribution detector. Blank pictures are not rejected.
