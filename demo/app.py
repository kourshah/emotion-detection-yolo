"""
Live Emotion Detection - web app (Gradio)

Run locally:   python app.py   -> open http://127.0.0.1:7860
Deploy free:   upload app.py, requirements.txt and best.pt to a Hugging Face Space (SDK: Gradio)

The browser streams webcam frames to the fine-tuned YOLO detector and shows
the annotated frame plus a confidence chart for each detected emotion.
"""
import os

import gradio as gr
from ultralytics import YOLO

WEIGHTS = os.getenv("WEIGHTS", "best.pt")
model = YOLO(WEIGHTS)
EMOTIONS = [str(n).capitalize() for n in model.names.values()]


def detect(frame, conf):
    if frame is None:
        return None, {}
    bgr = frame[:, :, ::-1]  # Gradio gives RGB; Ultralytics expects BGR for numpy input
    result = model.predict(bgr, conf=conf, verbose=False)[0]
    annotated = result.plot()[:, :, ::-1]  # back to RGB for display

    scores = {}
    for box in result.boxes:
        name = str(model.names[int(box.cls[0])]).capitalize()
        scores[name] = max(scores.get(name, 0.0), float(box.conf[0]))
    return annotated, scores


with gr.Blocks(title="Live Emotion Detection") as demo:
    gr.Markdown(
        "# Live Emotion Detection\n"
        "Allow camera access, then try to look **happy, sad, surprised, angry, fearful, disgusted** or neutral. "
        f"A fine-tuned YOLO model detects your face and classifies the emotion in one step.  \n"
        f"Classes: {', '.join(EMOTIONS)}"
    )
    with gr.Row():
        with gr.Column():
            cam = gr.Image(sources=["webcam"], streaming=True, label="Your camera")
            conf = gr.Slider(0.1, 0.9, value=0.4, step=0.05, label="Confidence threshold")
        with gr.Column():
            out = gr.Image(label="Detection")
            scores = gr.Label(label="Detected emotions", num_top_classes=3)

    cam.stream(detect, inputs=[cam, conf], outputs=[out, scores],
               stream_every=0.15, concurrency_limit=4)

    gr.Markdown("Model: YOLO, fine-tuned on Roboflow *emotion-pkesx* (CC BY 4.0).")

if __name__ == "__main__":
    demo.launch()
