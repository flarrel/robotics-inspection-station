# Tray Inspection Station

This local simulator shows how an assembly station can check a tray before sending it to an accept, reject, or manual-review lane. The operator can inspect a sample tray, see the camera image and routing decision, and type Indonesian commands to check the station or retry a capture.

## Run it

Use Python 3.12 on Apple silicon with macOS 14 or later. The first setup needs internet access for Python packages. Running the station after setup is local.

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

The simulator varies exposure, blur, tray position, and fixture appearance. The capture manifest records the label and camera group for each image. The loader checks readability, duplicates, labels, and that no camera group crosses splits.

The vision experiment compares OpenCV HOG and color features with logistic regression against a small TensorFlow CNN. The controller uses the CNN's class and confidence. The evaluation compares floating-point and weight-quantized inference, and chooses a variant and review cutoff on validation frames. The cutoff score charges 8 for the rate of missed defects, 2 for false rejects, and 1 for review. These weights describe the simulator's priorities and can be reevaluated if review is more costly.

The text experiment compares a scikit-learn character TF-IDF classifier with a small PyTorch network. The selected model maps supported phrases to fixed station actions. A confidence cutoff and a check for ambiguous or negated requests keep unsupported commands from changing station state.

## Evaluation

See [results.md](results.md) for one reference run, including split sizes, baseline comparisons, CPU latency, and observed errors. The notebook reads the same JSON used by the station. Its plots include the input images, class distribution, confusion matrices, and threshold trade-offs.

The camera images and operator phrases come from a controlled simulation. A different fixture, production lighting, or operator vocabulary needs its own test data.
