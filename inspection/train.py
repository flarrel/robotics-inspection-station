"""Train and benchmark local models against held-out camera and text examples."""

import argparse
import csv
import hashlib
import json
import os
import platform
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")

import cv2
import joblib
import numpy as np
import tensorflow as tf
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

from inspection.data import LABELS, capture
from inspection.language import UNKNOWN, UTTERANCES
from inspection.models import decide_intent, image_features, image_input, intent_network, route, text_features, tokens


def load_captures(root):
    groups, seen, splits = {}, set(), {"train": [], "validation": [], "test": []}
    with (root / "captures.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            path = root / "frames" / row["file"]
            digest = hashlib.sha256(path.read_bytes()).digest()
            frame = cv2.imread(str(path))
            label = int(row["label"])
            group, split = row["group"], row["split"]
            if digest in seen or frame is None or not 0 <= label < len(LABELS):
                raise ValueError(f"Invalid or repeated capture: {path}")
            if groups.setdefault(group, split) != split:
                raise ValueError(f"Capture group crosses splits: {group}")
            seen.add(digest)
            splits[split].append((image_input(frame), label, group, row["condition"], row["file"]))
    return splits


def image_metrics(labels, scores, cutoff):
    if not np.isfinite(scores).all():
        raise ValueError("Model produced non-finite scores")
    predicted = scores.argmax(axis=1)
    routes = np.array([route(label, float(row.max()), cutoff) for label, row in zip(predicted, scores, strict=True)])
    defects = labels != 0
    return {
        "n": len(labels), "macro_f1": float(f1_score(labels, predicted, average="macro")),
        "recall": recall_score(labels, predicted, labels=[0, 1, 2], average=None, zero_division=0).tolist(),
        "defect_recall": float(np.mean(routes[defects] == "reject")),
        "missed_defect_rate": float(np.mean(routes[defects] == "accept")),
        "false_reject_rate": float(np.mean(routes[~defects] == "reject")),
        "review_rate": float(np.mean(routes == "review")),
        "confusion": confusion_matrix(labels, predicted, labels=[0, 1, 2]).tolist(),
    }


def cutoff_curve(labels, scores):
    curve = []
    for cutoff in (.45, .55, .65, .75, .85, .95):
        metrics = image_metrics(labels, scores, cutoff)
        cost = 8 * metrics["missed_defect_rate"] + 2 * metrics["false_reject_rate"] + metrics["review_rate"]
        curve.append({"cutoff": cutoff, "cost": cost, **metrics})
    return curve


def boot_interval(rows, labels, scores, cutoff):
    groups = np.array([row[2] for row in rows])
    unique = np.unique(groups)
    indexes = [np.flatnonzero(groups == group) for group in unique]
    rng = np.random.default_rng(41)
    estimates = []
    for _ in range(300):
        draw = np.concatenate([indexes[i] for i in rng.integers(0, len(indexes), len(indexes))])
        estimates.append(image_metrics(labels[draw], scores[draw], cutoff)["defect_recall"])
    return np.percentile(estimates, [2.5, 97.5]).tolist()


def lite_infer(interpreter, image):
    input_index = interpreter.get_input_details()[0]["index"]
    output_index = interpreter.get_output_details()[0]["index"]
    interpreter.set_tensor(input_index, image[None])
    interpreter.invoke()
    return interpreter.get_tensor(output_index)[0]


def benchmark(predict, images):
    for image in images[:8]:
        predict(image)
    samples = []
    for image in images:
        start = time.perf_counter_ns()
        predict(image)
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return {"median_ms": float(np.median(samples)), "p95_ms": float(np.percentile(samples, 95)), "n": len(samples)}


def image_experiment(root, rows):
    x = {split: np.stack([row[0] for row in part]) for split, part in rows.items()}
    y = {split: np.array([row[1] for row in part]) for split, part in rows.items()}
    baseline = LogisticRegression(max_iter=300).fit(np.stack([image_features(i) for i in x["train"]]), y["train"])
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(64, 64, 3)),
        tf.keras.layers.Conv2D(12, 5, strides=2, activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(20, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(24, activation="relu"),
        tf.keras.layers.Dense(len(LABELS), activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    history = model.fit(x["train"], y["train"], validation_data=(x["validation"], y["validation"]), epochs=10, batch_size=32, verbose=2)

    @tf.function(input_signature=[tf.TensorSpec([1, 64, 64, 3], tf.float32)])
    def forward(image):
        return model(image, training=False)

    predictors, variants = {}, {}
    # Freeze trained weights before conversion so the exported graph
    # contains the values used in the Keras evaluation.
    concrete = convert_variables_to_constants_v2(forward.get_concrete_function())
    for variant in ("float", "quantized"):
        converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete])
        if variant == "quantized":
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
        model_bytes = converter.convert()
        (root / f"{variant}.tflite").write_bytes(model_bytes)
        interpreter = tf.lite.Interpreter(model_content=model_bytes, num_threads=1)
        interpreter.allocate_tensors()

        def predict(image, engine=interpreter):
            return lite_infer(engine, image)

        predictors[variant] = predict
        val_scores = np.stack([predict(i) for i in x["validation"]])
        curve = cutoff_curve(y["validation"], val_scores)
        chosen = min(curve, key=lambda point: (point["cost"], -point["cutoff"]))
        variants[variant] = {"bytes": len(model_bytes), "validation": chosen, "curve": curve,
                             "latency": benchmark(predict, x["validation"])}
    base_scores = baseline.predict_proba(np.stack([image_features(i) for i in x["validation"]]))
    base_curve = cutoff_curve(y["validation"], base_scores)
    base_val = min(base_curve, key=lambda point: (point["cost"], -point["cutoff"]))
    select = min(variants, key=lambda v: (variants[v]["validation"]["cost"], variants[v]["bytes"]))
    chosen = variants[select]["validation"]
    scores = {}
    for variant, predict in predictors.items():
        scores[variant] = np.stack([predict(i) for i in x["test"]])
        variants[variant]["test"] = image_metrics(y["test"], scores[variant], variants[variant]["validation"]["cutoff"])
    test = image_metrics(y["test"], scores[select], chosen["cutoff"])
    slices = {}
    for condition in sorted({row[3] for row in rows["test"]}):
        mask = np.array([row[3] == condition for row in rows["test"]])
        slices[condition] = image_metrics(y["test"][mask], scores[select][mask], chosen["cutoff"])
    basetest = baseline.predict_proba(np.stack([image_features(i) for i in x["test"]]))
    examples = []
    for row, score in zip(rows["test"], scores[select], strict=True):
        prediction = int(score.argmax())
        if prediction != row[1] or score.max() < chosen["cutoff"]:
            examples.append({"file": row[4], "condition": row[3], "expected": LABELS[row[1]],
                             "predicted": LABELS[prediction], "confidence": float(score.max())})
    return {"selected": select, "cutoff": chosen["cutoff"], "test": test, "variants": variants,
            "slices": slices, "baseline": image_metrics(y["test"], basetest, base_val["cutoff"]),
            "interval": boot_interval(rows["test"], y["test"], scores[select], chosen["cutoff"]),
            "examples": examples[:8], "training": history.history,
            "splits": {s: {"n": len(p), "groups": len({r[2] for r in p})} for s, p in rows.items()}}


def intent_experiment(root):
    intents = sorted(UTTERANCES)
    labels = [*intents, "unknown"]
    splits = [[(text, intent) for intent in intents for text in UTTERANCES[intent][i]] for i in range(3)]
    for split, unknown in zip(splits[1:], UNKNOWN, strict=True):
        split.extend((text, "unknown") for text in unknown)
    if len({text for split in splits for text, _ in split}) != sum(map(len, splits)):
        raise ValueError("Repeated operator phrase")
    train_x, train_y = zip(*splits[0])
    val_x, val_y = zip(*splits[1])
    test_x, test_y = zip(*splits[2])
    vocab = {word: i for i, word in enumerate(sorted({word for text in train_x for word in tokens(text)}))}
    network = intent_network(len(vocab), len(intents))
    opt = torch.optim.Adam(network.parameters(), lr=.025)
    train_matrix = torch.from_numpy(text_features(train_x, vocab))
    targets = torch.tensor([intents.index(y) for y in train_y])
    for _ in range(80):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(network(train_matrix), targets)
        loss.backward()
        opt.step()

    def torch_scores(texts):
        with torch.inference_mode():
            return network(torch.from_numpy(text_features(texts, vocab))).softmax(1).numpy()

    baseline = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4)),
                             LogisticRegression(alpha=.1, max_iter=300)).fit(train_x, train_y)
    methods = {"sklearn": baseline.predict_proba, "torch": torch_scores}
    choices = []
    for method, predict in methods.items():
        scores = predict(val_x)
        for cutoff in (.25, .35, .45, .55, .65, .75, .85, .95):
            predictions = decide_intent(val_x, scores, intents, cutoff)
            mistakes = sum(actual == "unknown" and pred != "unknown" for actual, pred in zip(val_y, predictions, strict=True))
            result = f1_score(val_y, predictions, labels=labels, average="macro", zero_division=0)
            choices.append((mistakes, -result, -cutoff, method))
    _, _, negative_cutoff, chosen = min(choices)
    cutoff = -negative_cutoff
    joblib.dump(baseline, root / "intent_baseline.joblib")
    torch.save(network.state_dict(), root / "intent_weights.pt")
    (root / "intent_vocab.json").write_text(json.dumps(vocab))
    results = {}
    for method, predict in methods.items():
        _, _, best, _ = min(entry for entry in choices if entry[3] == method)
        predictions = decide_intent(test_x, predict(test_x), intents, -best)
        results[method] = {"macro_f1": float(f1_score(test_y, predictions, labels=labels, average="macro", zero_division=0)),
                           "confusion": confusion_matrix(test_y, predictions, labels=labels).tolist(),
                           "cutoff": -best,
                           "errors": [{"text": t, "expected": y, "predicted": p}
                                      for t, y, p in zip(test_x, test_y, predictions, strict=True) if y != p]}
    return {"selected": chosen, "cutoff": cutoff, "labels": labels, "n": len(test_y), "models": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    tf.keras.utils.set_random_seed(41)
    torch.manual_seed(41)
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    capture(args.output)
    rows = load_captures(args.output)
    report = {"host": f"{platform.system()} {platform.machine()}", "vision": image_experiment(args.output, rows),
              "intent": intent_experiment(args.output)}
    (args.output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
