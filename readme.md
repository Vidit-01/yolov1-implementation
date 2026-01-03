
# YOLOv1 Object Detector (From Scratch) – PyTorch

A full **YOLOv1** implementation built from the ground up using **PyTorch**, trained and evaluated on **COCO 2017 val2017** for fast experimentation. This project is created for **learning and understanding one-stage object detectors**, grid-based localization, IoU-based assignment, bbox encoding/decoding, and NMS.

##  Why This Project Exists

Because I wanted to implement and learn object detection, and yolo is the pinnacle of object detection. 
## ✨ Key Features

*  **Full YOLOv1 architecture from scratch**
*  **COCO 2017 auto-download & preprocessing**
*  **7×7 Grid-based object localization**
*  **Predicts 2 boxes per cell (B=2) + 80 classes**
*  **Bounding box regression in YOLO format**
*  **Loss visualization & training loop**
*  **Non-Maximum Suppression (NMS) inference**
*  **Visualization: GT (red dashed) vs Predicted (green)**
*  CPU/GPU support


## Model Details

| Parameter    | Meaning                                  |
| ------------ | ---------------------------------------- |
| **S = 7**    | Grid size (7×7)                          |
| **B = 2**    | 2 bounding boxes predicted per grid cell |
| **C = 80**   | COCO object classes                      |
| Output shape | `[batch, 7, 7, (B*5 + C)]`               |

Each grid cell predicts:

```
[ x_center, y_center, width, height, confidence ] × 2 boxes + 80 class scores
```


## What This Implements

* Custom anchor-free, grid-based detector logic
* IoU computation manually for assignment
* Bbox encoding & decoding
* Hard constraints of YOLOv1 loss design
* Proposal recall is NOT the goal — full detection intuition is


## Training

```bash
python yolov1.py
```

* Uses **small number of images** (COCO val) to train fast
* Loss is stored & plotted over iterations
* Uses Adam optimizer, lr = `0.001`


## Inference Demo

The script automatically:

1. Runs model forward pass
2. Decodes bbox offsets
3. Filters low-confidence predictions (threshold 0.05)
4. Applies **NMS (IoU 0.5)**
5. Plots final predictions


## Sample Outputs

* Confidence scores printed per anchor
* Number of kept predictions before/after NMS
* Visualization comparing predictions vs ground truth


## Limitations

* Uses COCO **val2017 only**, not full train set (for learning)
* No data augmentation or multi-scale pyramid layers
* Accuracy is not optimized — this is for **conceptual mastery**


## Future Improvements

* Train on full COCO or a smaller custom dataset
* Add augmentation & learning rate schedulers
* Implement mAP evaluation
* Save model checkpoints
* Convert to YOLO loss-weight tuning for stability

