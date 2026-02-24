from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load model and data
model = joblib.load('traffic_model.joblib')
label_encoders = joblib.load('label_encoders.joblib')
feature_cols = joblib.load('feature_cols.joblib')

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/form')
def form():
    return render_template('form.html')

@app.route('/predict', methods=['POST'])
def predict():
    user_input = {
        'Location': request.form['Location'],
        'Time': request.form['Time'],
        'Temperature': float(request.form['Temperature']),
        'Humidity': float(request.form['Humidity']),
        'Conditions': request.form['Conditions'],
        'DayOfWeek': request.form['DayOfWeek'],
        'Month': request.form['Month'],
        'Events': request.form['Events'],
        'Speed': float(request.form['Speed']),
        'Occupancy': float(request.form['Occupancy']),
        'DayNight': request.form['DayNight'],
        'PublicHoliday': request.form['PublicHoliday']
    }

    df_input = pd.DataFrame([user_input])

    # Convert time to minutes
    df_input["Time"] = pd.to_datetime(df_input["Time"], format="%H:%M").dt.hour * 60 + pd.to_datetime(df_input["Time"], format="%H:%M").dt.minute

    # Encode categorical columns
    categorical_cols = ["Location", "Conditions", "DayOfWeek", "Month", "Events", "DayNight", "PublicHoliday"]
    for col in categorical_cols:
        try:
            df_input[col] = label_encoders[col].transform(df_input[col])
        except ValueError:
            df_input[col] = 0  # fallback if unseen

    df_input = df_input[feature_cols]

    # Predict
    prediction_encoded = model.predict(df_input)[0]
    traffic_level = label_encoders['TrafficLevel'].inverse_transform([prediction_encoded])[0]

    return render_template('result.html', prediction=traffic_level)


from flask import Flask, render_template, request, url_for
import os
import uuid
import glob
from speed_detector import run_yolo_speed_pipeline



UPLOAD_FOLDER = 'uploads'
OUTPUT_FOLDER = 'static/outputs'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

@app.route('/index')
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