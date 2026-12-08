# Training results: car-part segmentation

The Colab notebook (`notebooks/train_car_scanner.ipynb`) fine-tunes **YOLO11n-seg** on the
[Ultralytics Carparts-seg](https://docs.ultralytics.com/datasets/segment/carparts-seg/) dataset, so
the model learns to outline 23 parts of a car: doors, bumpers, hood, glass, lights, mirrors, wheels and so on.

This is a real run of that recipe, not a mock-up. It was scaled down to fit a 2-core CPU with no GPU.

| Setting | Value |
|---|---|
| Starting weights | YOLO11n-seg, pretrained on COCO |
| Data | 3,156 train, 401 validation and 276 test images; 23 classes |
| Image size | 320 px. The notebook default is 640, so a GPU run will score higher. |
| Epochs | 15 |
| Hardware | 2 CPU cores, no GPU |

## Scores on the 276 held-out test images

| Metric | Boxes | Masks (outlines) |
|---|---|---|
| mAP@50 | **0.666** | **0.668** |
| mAP@50–95 | 0.527 | 0.481 |

mAP@50 counts a prediction as right when it overlaps the true part by at least half. mAP@50–95
averages over stricter overlaps, up to 95%, so it is the harder score.

Validation mask mAP@50 went from 0.22 after epoch 1 to 0.58 by epoch 14, then levelled off.

![Training curves](training/curves.png)

## What it is good and bad at

**Strong (mask mAP@50–95 at or above 0.7): big, flat panels.**

| Part | Score |
|---|---|
| Front glass | 0.85 |
| Front bumper | 0.81 |
| Hood | 0.79 |
| Front door | 0.76 |
| Tailgate | 0.74 |
| Back glass | 0.73 |
| Back bumper | 0.72 |
| Back door | 0.71 |

**Weak (0.23–0.29): small parts and left/right pairs.** This covers lights, mirrors and wheels.

- Mirrors and lights are only a few pixels wide at 320 px.
- Left and right versions of a part look almost identical. The likely cause is that the model finds the part but picks the wrong side, though this run didn't measure that directly.
- Plain "front door" (0.76) scores far better than "front left door" (0.33), even though the shapes are the same.

**Wheels (0.29) fall short for a different reason.** In this dataset, wheels are often cut off at the edge of the photo or hidden behind other parts.

**Takeaways:**

- **Higher resolution will help most.** The notebook's 640 px on a free Colab GPU should lift the small parts the most.
- **Merge left and right classes** if the side doesn't matter. Doing that is close to a free accuracy gain.
- **More epochs help less.** The curves were already flattening at 15.

Predictions on validation images (left) next to the ground truth (right):

<p><img src="training/val-predictions.jpg" width="49%"> <img src="training/val-labels.jpg" width="49%"></p>

Precision vs recall and the confusion matrix on the test set:

<p><img src="training/test-mask-pr.png" width="49%"> <img src="training/test-confusion.png" width="49%"></p>

Full per-class numbers are in [`training/results.json`](training/results.json).

## Licence note

The trained weights (`best.pt` / `best.onnx`, 6 MB and 12 MB) are **not** committed. Ultralytics
YOLO and models trained with it are AGPL-3.0. Re-run the notebook to get your own copy.
