"""
Client-server application for three-class Alzheimer's disease staging.

Request flow: the browser uploads one image, the server decides whether it needs
cleaning, detects the imaging plane, scores it (CN / MCI / AD), applies the
confidence gate, forwards the result to the alert stations and returns JSON.

Run with "python app.py" and open http://127.0.0.1:5000.

Research prototype only. It is not a medical device and gives no diagnosis.
"""
import io
import traceback

from flask import Flask, jsonify, render_template, request
from PIL import Image

import config
import mcu_view
import preprocess
import viewdetect
from model import Classifier
from serial_bridge import SerialBridge


def _thumbnail(pil_img, box):
    image = pil_img.convert("RGB").copy()
    image.thumbnail((box, box))                 # keeps the aspect ratio
    return image


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_MB * 1024 * 1024
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.jinja_env.auto_reload = True

# Models and serial ports are opened once and reused by every request.
print("Loading classifier ...")
CLF = Classifier()
print("  ->", CLF.note)
BRIDGE = SerialBridge()
print("  -> serial:", BRIDGE.status())


@app.route("/")
def index():
    return render_template("index.html",
                           model=config.MODEL_NAME,
                           mode=CLF.mode,
                           note=CLF.note,
                           serial=BRIDGE.status(),
                           classes=config.CLASS_NAMES)


@app.route("/health")
def health():
    return jsonify(mode=CLF.mode, model=config.MODEL_NAME,
                   note=CLF.note, serial=BRIDGE.status())


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files or request.files["image"].filename == "":
        return jsonify(error="No image uploaded."), 400
    try:
        upload = request.files["image"]
        filename = upload.filename or ""
        pil = Image.open(io.BytesIO(upload.read()))   # held in memory only
        pil.load()
    except Exception:
        return jsonify(error="Could not read that file as an image."), 400

    try:
        # 1. Cleaning (only when required) and tensor preparation.
        prep = preprocess.prepare(pil)

        # 2. Imaging plane, then scoring.
        view = viewdetect.detect_view(pil, filename)
        probs, idx, scored_view, off_plane, classes, members = CLF.predict(
            prep["tensor"], view["view"])
        stage = classes[idx]
        confidence = float(probs[idx])

        # 3. Confidence and off-plane gate.
        ordered = sorted(probs, reverse=True)
        margin = ordered[0] - (ordered[1] if len(ordered) > 1 else 0.0)
        uncertain = (confidence < config.CONF_THRESHOLD
                     or margin < config.MARGIN_THRESHOLD)
        advisory = ""
        if uncertain:
            advisory = ("Uncertain — possible out-of-distribution input "
                        "(low confidence or the top classes are too close). "
                        "Interpret with caution; this is a proof-of-concept, "
                        "not a diagnosis.")
        if off_plane:
            message = (f"Detected a {view['long'].lower()} image, which is "
                       f"off-plane for this system, so no diagnosis is given. "
                       f"The system only stages the {config.MODEL_VIEW} plane "
                       f"that the study validated.")
            advisory = (advisory + " " + message).strip()
            uncertain = True

        # 4. Alert stations.
        station_code = "UNK" if (uncertain and config.OOD_SENDS_UNK) else stage
        dispatch = BRIDGE.send(station_code, confidence)
        stations = mcu_view.mcu_state(station_code, int(round(confidence * 100)))

        # 5. One response drives every panel of the page.
        return jsonify(
            stage=stage,
            stage_long=config.CLASS_LONG.get(stage, stage),
            confidence=round(confidence, 4),
            margin=round(float(margin), 4),
            uncertain=bool(uncertain),
            advisory=advisory,
            view=view["view"], view_long=view["long"],
            view_confidence=view["confidence"], view_method=view["method"],
            view_mismatch=bool(off_plane), model_view=config.MODEL_VIEW,
            scored_view=scored_view, available_views=CLF.views,
            ensemble=members,
            hardware_stage=station_code,
            probabilities={c: round(p, 4) for c, p in zip(classes, probs)},
            was_cleaned=prep["was_cleaned"],
            cleaning_reasons=prep["reasons"],
            mode=CLF.mode,
            model=config.MODEL_NAME,
            serial_dispatch=dispatch,
            mcu=stations,
            input_preview=preprocess.pil_to_base64_png(_thumbnail(pil, 260)),
            cleaned_preview=preprocess.pil_to_base64_png(prep["clean_img"]),
        )
    except Exception as error:
        traceback.print_exc()
        return jsonify(error=f"Prediction failed: {error}"), 500


if __name__ == "__main__":
    print(f"Serving on http://{config.HOST}:{config.PORT}  (mode={CLF.mode})")
    app.run(host=config.HOST, port=config.PORT, debug=False, threaded=True)
