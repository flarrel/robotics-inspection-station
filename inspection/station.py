"""Run the tray inspection simulator on localhost."""

import argparse
import base64
import json
import math
import os
from collections import deque
from pathlib import Path
from threading import Lock

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import joblib
import tensorflow as tf
import torch
from flask import Flask, jsonify, render_template, request

from inspection.data import LABELS, render
from inspection.models import decide_intent, image_input, intent_network, route, text_features

SCENARIOS = {"complete": 0, "missing clip": 1, "shifted cap": 2, "camera fault": None}


class Models:
    def __init__(self, root):
        report = json.loads((root / "results.json").read_text())
        vision = report["vision"]
        self.vision_cutoff = vision["cutoff"]
        self.engine = tf.lite.Interpreter(model_path=str(root / f'{vision["selected"]}.tflite'), num_threads=1)
        self.engine.allocate_tensors()
        self.engine_input = self.engine.get_input_details()[0]["index"]
        self.engine_output = self.engine.get_output_details()[0]["index"]
        intent = report["intent"]
        self.intents = intent["labels"][:-1]
        self.intent_cutoff = intent["cutoff"]
        if intent["selected"] == "sklearn":
            self.intent_scores = joblib.load(root / "intent_baseline.joblib").predict_proba
        else:
            vocabulary = json.loads((root / "intent_vocab.json").read_text())
            network = intent_network(len(vocabulary), len(self.intents))
            weights = torch.load(root / "intent_weights.pt", map_location="cpu", weights_only=True)
            network.load_state_dict(weights)
            network.eval()

            def score(texts):
                with torch.inference_mode():
                    matrix = torch.from_numpy(text_features(texts, vocabulary))
                    return network(matrix).softmax(1).numpy()

            self.intent_scores = score

    def vision(self, frame):
        self.engine.set_tensor(self.engine_input, image_input(frame)[None])
        self.engine.invoke()
        scores = self.engine.get_tensor(self.engine_output)[0]
        label = int(scores.argmax())
        confidence = float(scores[label])
        return label, confidence, route(label, confidence, self.vision_cutoff)

    def intent(self, text):
        scores = self.intent_scores([text])
        return decide_intent([text], scores, self.intents, self.intent_cutoff)[0]


class Station:
    def __init__(self, models):
        self.models = models
        self.paused = False
        self.events = deque(maxlen=20)
        self.sequence = 0
        self.last = None
        self.scenario = None
        self.frame = None

    def log(self, event, detail):
        self.sequence += 1
        self.events.appendleft({"sequence": self.sequence, "event": event, "detail": detail})

    def inspect(self, scenario):
        if self.paused:
            return "Stasiun dijeda. Lanjutkan sebelum memeriksa baki."
        self.scenario = scenario
        self.log("capture", scenario)
        label = SCENARIOS[scenario]
        self.frame = None
        if label is None:
            self.last = {"route": "review", "label": "camera unavailable", "confidence": None}
        else:
            frame, _ = render(70 + self.sequence % 12, self.sequence, label)
            predicted, confidence, destination = self.models.vision(frame)
            ok, buffer = cv2.imencode(".png", frame)
            if not ok:
                raise RuntimeError("Image encoding failed")
            self.frame = base64.b64encode(buffer).decode("ascii")
            self.last = {"route": destination, "label": LABELS[predicted],
                         "confidence": confidence if math.isfinite(confidence) else None}
        self.log("decision", f'{self.last["route"]}: {self.last["label"]}')
        return "Pemeriksaan selesai."

    def command(self, text):
        intent = self.models.intent(text)
        self.log("command", intent)
        if intent == "pause":
            self.paused = True
            return "Stasiun dijeda."
        if intent == "resume":
            self.paused = False
            return "Stasiun aktif."
        if intent == "status":
            return "Stasiun dijeda." if self.paused else "Stasiun aktif."
        if intent == "explain":
            if not self.last:
                return "Belum ada hasil pemeriksaan."
            return f'Hasil terakhir: {self.last["route"]} ({self.last["label"]}).'
        if intent == "retry":
            return self.inspect(self.scenario) if self.scenario else "Belum ada baki untuk diperiksa ulang."
        return "Perintah belum dikenali. Coba cek status, jeda, lanjutkan, atau ulang foto."

    def state(self, message=""):
        return {"paused": self.paused, "last": self.last, "frame": self.frame,
                "events": list(self.events), "message": message}


def create_app(station):
    app = Flask(__name__)
    lock = Lock()

    @app.get("/")
    def home():
        return render_template("index.html", scenarios=SCENARIOS)

    @app.get("/state")
    def state():
        with lock:
            return jsonify(station.state())

    @app.post("/inspect")
    def inspect():
        scenario = request.form.get("scenario")
        if scenario not in SCENARIOS:
            return jsonify({"error": "Choose a listed tray scenario."}), 400
        with lock:
            return jsonify(station.state(station.inspect(scenario)))

    @app.post("/command")
    def command():
        text = request.form.get("text", "").strip()
        if not 1 <= len(text) <= 240:
            return jsonify({"error": "Enter a command with 1–240 characters."}), 400
        with lock:
            return jsonify(station.state(station.command(text)))

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    create_app(Station(Models(args.artifacts))).run(host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
