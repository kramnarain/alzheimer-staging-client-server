# Client-server Alzheimer's staging from structural MRI

Code of the client-server system described in *An End-to-End Client-Server System for
Three-Class Alzheimer's Staging from Structural MRI with Automatic Cleaning, Content-Based
View Detection and Uncertainty Gating*. A browser client sends an MRI slice to a Python
server, which cleans the image if needed, detects the image plane, stages it as CN, MCI or
AD with MambAD alone or with a weighted ensemble of MambAD, ConvNeXt and CoAtNet, withholds
uncertain or off-plane results, and mirrors the answer on two simulated alert stations.

**Research code only. It is not a medical device, it has not been clinically validated
and it must not be used for diagnosis or care decisions.** No human participants were
involved. The repository contains no images or patient data.

## Contents

| Folder or file | Purpose |
|---|---|
| `server/app.py` | Web server with the routes `/`, `/health` and `/predict`. |
| `server/preprocess.py` | Two-dimensional cleaning decision and conversion to the model input. |
| `server/viewdetect.py` | Plane detection from symmetry scores and the small ViewNet classifier. |
| `server/model.py` | Checkpoint discovery, model definitions, ensemble weighting and the confidence gate. |
| `server/mcu_view.py`, `server/serial_bridge.py` | Alert station state and the serial link to the boards. |
| `server/config.py` | Settings and thresholds. |
| `server/templates/index.html` | Client page. |
| `firmware/` | Arduino sketches for the two alert stations (not built in hardware). |
| `scripts/run_server.bat` | Windows launcher. |

## Run the server

```
pip install -r requirements.txt
cd server
python app.py
```

Open <http://127.0.0.1:5000>. Put checkpoints named `ckpt_<model>_<cohort>_<plane>.pt`
(and the optional `view_classifier.pt`) in `checkpoints/`. Trained weights are not
distributed. Without them the server starts in DEMO mode with clearly labelled
placeholder predictions. Set `AD_MAMBAD_ONLY=1` to score with MambAD alone; the default
is the ensemble. Other settings are in `server/config.py`, with the environment variables
`AD_CKPT_DIR`, `AD_COHORT`, `AD_HOST`, `AD_PORT`, `AD_MEGA1` and `AD_MEGA2`.

| Route | Method | Purpose |
|---|---|---|
| `/` | GET | Web page |
| `/health` | GET | Mode, model and serial status |
| `/predict` | POST | Multipart field `image`; returns the stage, probabilities, plane, gate decision, cleaning record, station state and previews as JSON |

The server listens on the local machine only. It is a development server without
authentication or encryption.

## Known limitations

* Plane detection is a tuned heuristic and the confidence gate is not a trained
  out-of-distribution detector. Blank pictures are not rejected.
* The checkpoints used with the published results were trained on slices that lie on their
  side relative to upright uploads, so results on upright images should be read with care.
"@
