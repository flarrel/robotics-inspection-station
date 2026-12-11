# Tray Inspection Station

Tray Inspection Station checks assembly trays for a missing clip or a shifted cap. It routes each tray to accept, reject, or manual review and records the decision in an event log. Operators can type Indonesian commands to check status, ask about the last decision, pause or resume the station, and retry a capture.

## Run it

Use Python 3.12 on Apple silicon with macOS 14 or later. Setup downloads the Python packages. After setup, the station runs locally with a simulated overhead camera and sorter.

```sh
mkdir tray-inspection
cd tray-inspection
git clone https://github.com/flarrel/robotics-inspection-station.git repo
cd repo
./station setup
./station train
./station serve
```

Open http://127.0.0.1:8000. Inspect **Complete**, **Missing clip**, **Shifted cap**, or **Camera fault**. Then try `cek status`, `kenapa ditolak`, `jeda mesin`, `lanjutkan mesin`, or `ambil foto ulang`. The event log shows what the station did. A paused station blocks inspection until it resumes.

`./station test` checks image routing, camera faults, and operator commands through the application. `./station notebook` runs the analysis notebook and saves its figures in `../runtime/evaluation.ipynb`. The trained models, generated captures, and full report are in `../runtime/artifacts/`. Set `STATION_RUNTIME` to choose a different directory within your project.

## How it works

Camera captures vary in exposure, blur, tray position, and fixture appearance. The capture manifest records the label and camera group for each image. The loader checks readability, duplicates, labels, and that no camera group crosses splits.

The vision experiment compares OpenCV HOG and color features with logistic regression against a small TensorFlow CNN. The controller uses the CNN's class and confidence. The evaluation compares floating-point and weight-quantized inference, and chooses a variant and review cutoff on validation frames. The cutoff score charges 8 for the rate of missed defects, 2 for false rejects, and 1 for review. This gives missed defects the highest cost and uses manual review for uncertain decisions.

The text experiment compares a scikit-learn character TF-IDF classifier with a small PyTorch network. The selected model maps supported phrases to fixed station actions. A confidence cutoff and a check for ambiguous or negated requests keep unsupported commands from changing station state.

## Evaluation

See [results.md](results.md) for one reference run, including split sizes, baseline comparisons, CPU latency, and observed errors. The notebook reads the same JSON used by the station. Its plots include the input images, class distribution, confusion matrices, and threshold trade-offs.
