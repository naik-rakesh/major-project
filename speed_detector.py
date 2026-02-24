import os
import cv2
from ultralytics import YOLO
from speed import SpeedEstimator

def run_yolo_speed_pipeline(input_video_path, output_video_path="static/output.mp4"):
    model = YOLO("yolov10n.pt")
    names = model.model.names
    speed_obj = SpeedEstimator(reg_pts=[(0, 288), (1019, 288)], names=names)

    cap = cv2.VideoCapture(input_video_path)

    if not cap.isOpened():
        print("❌ Could not open input video")
        return

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, 20.0, (1020, 500))

    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        if frame_count % 3 != 0:
            continue

        frame = cv2.resize(frame, (1020, 500))
        tracks = model.track(frame, persist=True, classes=None)
        im0 = speed_obj.estimate_speed(frame, tracks)
        out.write(im0)

    # Save the final video

    # Return traffic info to Flas

    cap.release()
    out.release()  # ← VERY IMPORTANT
    print("✅ Video written to:", output_video_path) 
