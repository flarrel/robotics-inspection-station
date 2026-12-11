# Evaluation

Reference run on macOS Apple silicon with CPU inference.

## Data and method

| Split | Camera groups | Images |
| --- | ---: | ---: |
| Train | 48 | 1,152 |
| Validation | 6 | 144 |
| Test | 6 | 144 |

Each group contains all three tray labels. The text split used 40 training phrases, 14 validation phrases, and 20 test phrases. The validation and test sets include unsupported or ambiguous requests. Model and confidence choices used the validation sets.

## Image inspection

| Model | Test macro-F1 | Defects rejected | Good trays rejected | Trays sent for review | Size | CPU p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| OpenCV HOG and logistic regression | 100% | 96/96 | 0/48 | 0/144 | — | — |
| TensorFlow CNN, float | 100% | 96/96 | 0/48 | 2/144 | 83.1 KiB | 0.050 ms |
| TensorFlow CNN, weight-quantized | 100% | 96/96 | 0/48 | 2/144 | 26.7 KiB | 0.047 ms |

No defect was routed to accept in this run. The station uses the weight-quantized CNN, which was about 68% smaller than the float version at the same test scores. The OpenCV baseline matched the CNN on classification and routed both reviewed trays to accept. These images do not establish a classification advantage for the CNN. CPU latency is for a single-image model call measured on 144 validation images after warm-up.

The station's confidence cutoff was 0.95. The two reviewed trays were complete. One dim frame scored 94.6% and one blurred frame scored 58.5% for the complete label. The 300-draw group bootstrap returned 100–100% defect recall because every defect was rejected in all six test groups. The interval reflects only the six held-out groups from this camera setup.

## Operator commands

| Model | Test macro-F1 | Correct decisions | Unsupported requests declined |
| --- | ---: | ---: | ---: |
| scikit-learn character TF-IDF | 95.2% | 19/20 | 5/5 |
| PyTorch token classifier | 95.2% | 19/20 | 5/5 |

The station uses the PyTorch classifier at a validation cutoff of 0.95. It declined `tolong ulangi pemeriksaan`, a valid retry request in the test set. The scikit-learn model missed a status request. These results cover the supplied phrases and give a starting point for testing with new operator vocabulary.

## Limits

The image results cover generated captures of one tray design. The command results cover 20 test phrases. Different fixtures, camera setups, or operator vocabulary need their own test data. Timing covers model inference only.
