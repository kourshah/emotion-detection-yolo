"""
Live Emotion Detection - webcam demo (runs locally)

Opens your webcam, runs the fine-tuned YOLO emotion detector on every frame,
and shows a box around each face with the predicted emotion and confidence.

Usage:
    python webcam_demo.py                      # uses best.pt in this folder
    python webcam_demo.py --weights path/to/best.pt --conf 0.4 --camera 0

Keys:  Q or ESC = quit,  S = save a screenshot
"""
import argparse
import time

import cv2
from ultralytics import YOLO


def draw_banner(frame, text, fps):
    """Dark bar at the top showing the strongest emotion and FPS."""
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 50), (30, 30, 30), -1)
    cv2.putText(frame, text, (15, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    cv2.putText(frame, f"{fps:4.1f} FPS", (w - 140, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (180, 180, 180), 2)
    cv2.putText(frame, "Q: quit   S: screenshot", (15, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1)


def main():
    parser = argparse.ArgumentParser(description="Live webcam emotion detection")
    parser.add_argument("--weights", default="best.pt", help="trained YOLO weights")
    parser.add_argument("--camera", type=int, default=0, help="webcam index")
    parser.add_argument("--conf", type=float, default=0.4, help="confidence threshold")
    args = parser.parse_args()

    model = YOLO(args.weights)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Could not open webcam {args.camera}. Try --camera 1.")

    prev = time.time()
    fps = 0.0
    shot = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)  # mirror view feels natural

        result = model.predict(frame, conf=args.conf, verbose=False)[0]
        annotated = result.plot()

        if len(result.boxes):
            best = max(result.boxes, key=lambda b: float(b.conf[0]))
            label = f"{model.names[int(best.cls[0])].capitalize()}  {float(best.conf[0]):.0%}"
        else:
            label = "No face detected"

        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev, 1e-6))
        prev = now
        draw_banner(annotated, label, fps)

        cv2.imshow("Live Emotion Detection (YOLO)", annotated)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("s"):
            shot += 1
            name = f"screenshot_{shot}.png"
            cv2.imwrite(name, annotated)
            print("Saved", name)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
