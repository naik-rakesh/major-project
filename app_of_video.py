from flask import Flask, render_template, request, url_for
import os
import uuid
import glob
from speed_detector import run_yolo_speed_pipeline

app = Flask(__name__)

UPLOAD_FOLDER = 'uploads'
OUTPUT_FOLDER = 'static/outputs'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/track', methods=['POST'])
def track():
    video = request.files.get('video')

    if video:
        # Clean up all previously uploaded and output files
        for f in glob.glob(os.path.join(UPLOAD_FOLDER, '*')):
            try:
                os.remove(f)
            except Exception as e:
                print(f"Skipping {f}: {e}")

        for f in glob.glob(os.path.join(OUTPUT_FOLDER, '*')):
            try:
                os.remove(f)
            except Exception as e:
                print(f"Skipping {f}: {e}")

        # Generate unique filenames
        unique_id = str(uuid.uuid4())
        input_filename = f"{unique_id}_{video.filename}"
        output_filename = f"{unique_id}_output.mp4"

        input_path = os.path.join(UPLOAD_FOLDER, input_filename)
        output_path = os.path.join(OUTPUT_FOLDER, output_filename)

        # Save uploaded video
        video.save(input_path)

        # Run YOLO + speed estimator
        traffic_info = run_yolo_speed_pipeline(input_path, output_path)

        return render_template('result_of_video.html',
                               video_path=f"outputs/{output_filename}")

    return "No video uploaded", 400


if __name__ == '__main__':
    app.run(debug=True)  