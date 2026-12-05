# Phase 4


OBJECT DETECTION FOR AGRICULTURE

Four hands-on Google Colab exercises that go from the maths behind detection (IoU, NMS) to running YOLOv8 and fine-tuning it on a weed dataset.


LIBRARIES USED AND THEIR PURPOSES

Installed libraries:

1. torch (PyTorch)
   Tensor maths and GPU support. Used to store boxes as tensors and compute IoU and NMS (Days 13 and 14). It is also what YOLOv8 runs on, and it checks GPU availability with torch.cuda.is_available().

2. torchvision
   Provides torchvision.ops.nms, the library version of NMS, used to verify my own NMS code (Day 14).

3. ultralytics
   The YOLOv8 package. Used to load models (YOLO), run inference, train on a custom dataset, validate (mAP, precision, recall) and predict (Days 15 and 16).

4. matplotlib
   Plotting. Used to draw ground truth and predicted boxes, and to display annotated images from r.plot().

5. pyyaml (imported as yaml)
   Reads and writes YAML files. Used to read the Roboflow data.yaml and write data_fixed.yaml with absolute paths (Day 16).

Python standard library and Colab modules:

6. os
   File and folder checks (os.path.exists, os.listdir, os.path.abspath).

7. glob
   Finds files by pattern, for example data.yaml, images, and best.pt.

8. zipfile
   Unzips the Roboflow dataset.

9. shutil
   Deletes old folders before re-extracting (shutil.rmtree).

10. urllib.request
    Downloads the sample image (bus.jpg).

11. google.colab.files
    Uploads the dataset zip from my computer into Colab.

12. traceback (optional, used while debugging)
    Prints the full error message when a cell fails.

13. collections.Counter (optional)
    Counts detections per class.

Install command: !pip -q install ultralytics (this also installs torch, torchvision, matplotlib and pyyaml if missing; Colab already includes most of them)


ENVIRONMENT

Platform: Google Colab
Hardware: T4 GPU (Runtime > Change runtime type > T4 GPU)
Language: Python 3


DATASETS USED

Day 13: IoU
Dataset: 5 hand-written apple boxes with simulated predictions
Type: Synthetic (coordinates written in code)
Purpose: Test the IoU function

Day 14: NMS
Dataset: 9 mock weed boxes with confidence scores (3 clusters)
Type: Synthetic (coordinates written in code)
Purpose: Test NMS

Day 15: YOLOv8 Inference
Dataset: bus.jpg sample image and yolov8n.pt weights
Type: Image plus pre-trained COCO model (80 classes)
Source: Ultralytics
Purpose: Test pre-trained inference

Day 16: Custom Training
Dataset: Weed Stems v1 (Weed Stems.v1i.yolov8.zip)
Type: Labelled images in YOLO format (train, valid, test folders and data.yaml)
Source: Roboflow Universe (https://universe.roboflow.com)
Purpose: Fine-tune YOLOv8n and count weeds
Classes: ___
Images (train / valid / test): ___ / ___ / ___


##DAY 13: IoU (INTERSECTION OVER UNION)

Concept: IoU is the overlap area divided by the union area. 1 is a perfect match, 0 is no overlap, and 0.5 is the usual cutoff for a correct detection.

Dataset: 5 hand-written apple boxes in [x1, y1, x2, y2] format, with predictions made by shifting them.

Important commands:

1. import torch
   Tensor maths for the boxes.

2. torch.tensor([...], dtype=torch.float32)
   Stores boxes as float tensors.

3. torch.max(a[0], b[0]) and torch.min(a[2], b[2])
   Find the corners of the overlap rectangle.

4. (x2 - x1).clamp(0)
   Sets negative width or height to 0, so non-overlapping boxes give IoU 0 instead of a negative number.

5. union = area_a + area_b - inter
   Computes the union area.

6. inter / (union + eps)
   Computes IoU, with eps to avoid division by zero.

7. score >= 0.5
   The HIT or MISS decision.

Result: Slightly shifted boxes scored high (HIT), a badly shifted box was a MISS, and a box with no overlap scored exactly 0.


##DAY 14: NON-MAXIMUM SUPPRESSION (NMS)

Concept: A detector outputs several boxes for one object. NMS keeps the highest confidence box, removes others that overlap it above a threshold, and repeats.

Dataset: 9 mock weed boxes in 3 clusters (5, 3 and 1 boxes) with confidence scores.

Important commands:

1. scores.argsort(descending=True).tolist()
   Orders box indices from highest to lowest confidence.

2. order.pop(0)
   Takes the best remaining box.

3. keep.append(i)
   Keeps that box.

4. [j for j in order if iou(boxes[i], boxes[j]) < thr]
   Drops duplicates that overlap too much.

5. while order:
   Repeats until no boxes are left.

6. torchvision.ops.nms(boxes, scores, thr)
   Library version of NMS, used to verify my own.

7. for t in [0.1, 0.3, 0.5, 0.7, 0.9]
   Threshold sweep.

Result: At threshold 0.5, 9 boxes became 3 (one per weed), matching torchvision.

Watch out: A threshold that is too low merges neighbouring plants, and one that is too high leaves duplicates.


##DAY 15: PRE-TRAINED YOLOv8 INFERENCE

Concept: Ultralytics packages YOLOv8 for loading, predicting and training. Sizes n, s, m, l and x trade accuracy for speed and memory. Nano is the safe choice on a free T4.

Dataset: Ultralytics sample image bus.jpg with COCO pre-trained yolov8n.pt (80 classes).

Important commands:

1. !pip -q install ultralytics
   Installs YOLOv8.

2. torch.cuda.is_available()
   Checks that the GPU is active.

3. urllib.request.urlretrieve(url, "sample.jpg")
   Downloads a test image.

4. YOLO("yolov8n.pt")
   Loads the pre-trained nano model (downloads the first time).

5. model(img_path, conf=0.25)
   Runs inference and drops detections below 25% confidence.

6. r = results[0]
   Gets the result for the first image.

7. r.boxes, box.xyxy, box.cls, box.conf
   Give the boxes, class ids and confidences.

8. model.names[int(cls)]
   Converts a class id to a name.

9. r.plot()[..., ::-1]
   Draws the boxes and converts BGR to RGB for Matplotlib.

Key learnings:

1. The input must be an image or video file. Passing a .zip raised FileNotFoundError.
2. COCO weights do not know weeds or crop diseases, so custom training is needed.


##DAY 16: CUSTOM TRAINING AND COUNTING (WEED STEMS)

Concept: Custom detection needs labelled images and a data.yaml with the train and val paths and class names. Fine-tuning starts from pre-trained weights, so 20 epochs can work on a small dataset. Counting detections per image gives a simple proxy (weed pressure here, yield for fruit).

Dataset: Weed Stems v1 from Roboflow Universe, exported in YOLOv8 format.

Important commands:

1. from google.colab import files; files.upload()
   Uploads the dataset zip into Colab.

2. zipfile.ZipFile(zip).extractall("weed_data")
   Unzips the dataset.

3. glob.glob("weed_data/**/data.yaml", recursive=True)
   Finds data.yaml even in nested folders.

4. yaml.safe_load and yaml.dump
   Read the original YAML and write data_fixed.yaml with absolute paths.

5. assert torch.cuda.is_available()
   Stops early if there is no GPU, since CPU training is very slow.

6. model.train(data=..., epochs=20, imgsz=640, batch=16, device=0)
   Fine-tunes YOLOv8n.

7. glob.glob("**/weights/best.pt")
   Locates the best weights.

8. YOLO(best).val(data=...)
   Evaluates on the validation set.

9. m.box.map50, m.box.map, m.box.mp, m.box.mr
   Give mAP@0.5, mAP@0.5:0.95, precision and recall.

10. model.predict(img, conf=0.25)
    Predicts on a single image.

11. len(r.boxes)
    Gives the predicted count after NMS.

12. Counting lines in the .txt label file
    Gives the ground truth count per image.

13. !nvidia-smi
    Checks GPU status.

Results (fill in from your run):

mAP@0.5: ___
mAP@0.5:0.95: ___
Precision: ___
Recall: ___
Mean absolute count error: ___ weeds per image

Problems faced and fixes:

Problem 1: FileNotFoundError for the zip
Cause: Colab wipes files when the runtime restarts.
Fix: Re-upload the zip after each restart.

Problem 2: KeyboardInterrupt in model.train
Cause: Training was stopped manually because it was slow, probably running on CPU.
Fix: Use the T4 GPU and let training finish.

Problem 3: Dataset path errors
Cause: Relative paths in Roboflow's data.yaml.
Fix: Rewrite the YAML with absolute paths.

Key learnings:

1. Counts miss hidden or overlapping plants, so treat them as estimates and validate against hand counts.
2. Changing conf (for example 0.15 vs 0.4) changes the count error.


HOW THE DAYS CONNECT

IoU (Day 13) is used inside NMS (Day 14). NMS runs inside YOLO prediction (Day 15), and mAP@0.5 in Day 16 uses the IoU 0.5 cutoff from Day 13.


HOW TO RUN

1. Open Google Colab and set Runtime > Change runtime type > T4 GPU.
2. Run !pip -q install ultralytics.
3. Run each day's code in order.
4. For Day 16, upload the Weed Stems zip first (re-upload after any runtime restart).


SKILLS PRACTISED

IoU, NMS, YOLOv8 inference, custom dataset training, evaluation metrics (mAP, precision, recall), counting as a weed pressure and yield proxy
