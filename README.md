# Emotion Detection with YOLOv8 & YOLO11

Detects faces in an image **and** classifies their emotion in a single pass: **Happy, Sad, Surprise, Angry, Fear, Disgust, Neutral**. Includes a **live webcam demo**: make a face and the model labels it in real time.

**Author:** Kai (Kourosh) Shahram

### ▶ [Try it live in your browser](https://kourshah.github.io/emotion-detection-yolo/)
Open the link, click **Start camera** and change your expression. The model runs on your own device; no video leaves your computer.

## Highlights
- Emotion recognition framed as **object detection**: one model localizes the face and labels the emotion together
- **Transfer learning** from COCO-pretrained YOLOv8 weights (COCO has no emotion classes)
- **YOLOv8n: mAP50 60.5%**, **YOLO11s: mAP50 59.9%** across 7 emotion classes (both trained by me)
- **Live browser demo** (GitHub Pages): the model is exported to **ONNX** and runs client-side with **ONNX Runtime Web** (WebGPU, WebAssembly fallback)
- Desktop demos: a webcam app (OpenCV) and a local web app (Gradio)

## Approach
1. **First approach, classification:** FER-2013 (48×48 grayscale faces). A CNN from scratch reached 35.0% accuracy, and an MTCNN face detector + MobileNetV2 classifier reached 45.9%. Classification only names the emotion. It cannot say *where* the face is.
2. **Final approach, object detection:** the [emotion-pkesx](https://universe.roboflow.com/munirah-1tk9r/emotion-pkesx/dataset/3) dataset (Roboflow, CC BY 4.0) annotates each emotion as its own bounding-box class, so a single YOLO model does both steps at once.

## Dataset
7 classes, 550–920 annotated faces per class in the training set, so every class is well above the 200-per-class minimum.

![Class distribution](assets/class_distribution.png)

## Training
YOLOv8n, transfer learning from COCO weights, 30 epochs, 640 px images, batch 16, early stopping (patience 10), Tesla T4 GPU.

![Training curves](assets/training_curves.png)

## Results (validation set, 431 images)
| Metric | Value |
|---|---|
| **mAP50** | **60.5%** |
| mAP50-95 | 38.6% |
| Precision | 58.3% |
| Recall | 60.0% |
| Inference | ~2.4 ms per image (T4) |

**Per class (mAP50):**

| Happy | Sad | Surprise | Fear | Angry | Neutral | Disgust |
|---|---|---|---|---|---|---|
| 74.7% | 68.9% | 64.6% | 60.9% | 53.4% | 52.5% | 48.2% |

Clear expressions such as **Happy** and **Sad** are the easiest to detect. Subtle ones such as **Disgust** and **Neutral** are hardest, and they are often confused with similar expressions.

## Team benchmark
This work was part of a team project (AASD 4014 Deep Learning II, George Brown Polytechnic, 2026) that I led as project manager. The team compared seven detectors on the same dataset:

| Model | mAP50 |
|---|---|
| SSDLite + MobileNetV3 | 52.7% |
| Faster R-CNN | 58.0% |
| RetinaNet | 59.4% |
| **YOLOv8n (mine)** | **60.5%** |
| YOLO11n | 65.6% |
| YOLO11s (team run) | 67.2% |
| **YOLO11s (mine, live demo)** | **59.9%** |

The newer YOLO11 models scored highest, and the lightweight SSDLite scored lowest. Both of my notebooks (YOLOv8n and YOLO11s) are published here; the live demo uses my YOLO11s model.

## Live browser demo: how it works
The live demo runs a **YOLO11s** model that I fine-tuned on the same dataset (30 epochs, 640 px, early stopping, **mAP50 59.9%**). The dataset is small, so predictions vary with lighting, camera angle and how strong the expression is.

1. The trained PyTorch model is exported to **ONNX** (`yolo export format=onnx`).
2. A static web page (`docs/`) loads the model with **ONNX Runtime Web**. It uses the GPU through **WebGPU** where available, otherwise **WebAssembly** on the CPU.
3. Each webcam frame is letterboxed to 640×640, run through the model, and decoded in JavaScript (box decoding + non-maximum suppression). The boxes and emotion labels are drawn on the mirrored video.
4. Everything runs on the visitor's device: no server, no installation, and the camera video is never uploaded.

The model file (38 MB) is split into two parts under GitHub's 25 MB upload limit and joined in the browser.

## Repository structure
```
notebooks/emotion_detection_yolov8.ipynb   YOLOv8n: data analysis, training, evaluation, sample predictions
notebooks/emotion_detection_yolo11s.ipynb  YOLO11s: same steps as YOLOv8n, plus ONNX export (live demo model)
demo/webcam_demo.py                        live webcam demo (desktop window)
demo/app.py                                local web app (Gradio)
docs/                                      live browser demo (GitHub Pages): index.html, detector.js, model/
assets/                                    charts used in this README
requirements.txt
```

## How to run

**Train:** open the notebook in Google Colab or Kaggle with a GPU. You need a free [Roboflow](https://roboflow.com) API key. Set it as the environment variable `ROBOFLOW_API_KEY`, or paste it in Section 2. Never commit a real key.

**Live demo:** copy your trained `best.pt` into `demo/`, then:
```bash
pip install -r requirements.txt
cd demo
python webcam_demo.py      # desktop window: Q to quit, S to save a screenshot
python app.py              # browser app at http://127.0.0.1:7860
```

## Tech stack
Python · Ultralytics YOLO · PyTorch · ONNX · ONNX Runtime Web · JavaScript · WebGPU · OpenCV · Gradio · Roboflow · Google Colab (T4 GPU) · GitHub Pages

## Credits
Dataset: [emotion-pkesx](https://universe.roboflow.com/munirah-1tk9r/emotion-pkesx/dataset/3) by munirah-1tk9r on Roboflow Universe, CC BY 4.0.
