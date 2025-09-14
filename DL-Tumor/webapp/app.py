import os
from flask import Flask, request, render_template, redirect, url_for, session, send_file
from werkzeug.utils import secure_filename
from tensorflow.keras.models import load_model
import numpy as np
import cv2
import tempfile
from datetime import datetime

# Define the folder for uploads and allowed file extensions
UPLOAD_FOLDER = 'static/uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

# Initialize the Flask application
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['SECRET_KEY'] = os.urandom(24) # Secret key for sessions

# Load your trained Keras model. Ensure the path is correct.
MODEL_PATH = '../models/cnn-parameters-improvement-08-0.84.keras'
try:
    model = load_model(MODEL_PATH)
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

# Define your labels for the model's output
labels = ['minangioma', 'glioma', 'no_tumor', 'pituitary']

# Create the upload directory if it doesn't exist
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Helper function to check for allowed file extensions
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Helper function to preprocess the image for the model
def preprocess_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None # Return None if image could not be read
    img = cv2.resize(img, (256, 256))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    return img

# Welcome page route
@app.route('/')
def welcome():
    return render_template('welcome.html')

# Main upload route for GET and POST requests
@app.route('/upload', methods=['GET', 'POST'])
def upload():
    if request.method == 'POST':
        # Get patient information from the form
        patient_id = request.form.get('patientId')
        patient_name = request.form.get('patientName')
        dob = request.form.get('patientDob')
        patient_age = None
        gender = None
        
        # Check if the file part is in the request
        if 'file' not in request.files:
            return render_template('index.html', error='No file part')
        
        file = request.files['file']
        
        # Check if a file was selected
        if file.filename == '':
            return render_template('index.html', error='No selected file')
        
        if file and allowed_file(file.filename):
            # Sanitize filename and save the file
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            # Preprocess the image and get the prediction
            img_to_predict = preprocess_image(filepath)
            if img_to_predict is None:
                return render_template('index.html', error='Error reading image file')
                
            pred = model.predict(img_to_predict)
            pred_class = labels[np.argmax(pred)]
            
            # Store data in the session for later access (e.g., for report generation)
            session['patient_data'] = {
                'id': patient_id,
                'name': patient_name,
                'dob': dob,
                'age': patient_age,
                'gender': gender,
                'prediction': pred_class
            }

            # Render the result page with all the data
            return render_template(
                'result.html',
                patient_id=patient_id,
                patient_name=patient_name,
                dob=dob,
                patient_age=patient_age,
                gender=gender,
                prediction=pred_class,
                filename=filename
            )
    
    # Render the initial form page for GET requests
    return render_template('index.html')

# Route to serve the uploaded files
@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return redirect(url_for('static', filename='uploads/' + filename), code=301)

# Route to generate and download the report
@app.route('/download_report')
def download_report():
    patient_data = session.get('patient_data')
    if not patient_data:
        return "Patient data not found.", 404

    # Create a temporary file to hold the report content
    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt', prefix='report_') as temp:
        report_content = f"""
Brain Tumor Classification Report

Patient ID: {patient_data['id']}
Patient Name: {patient_data['name']}
            Date of Birth: {patient_data.get('dob', 'N/A')}

Prediction Result: {patient_data['prediction'].capitalize()}

Disclaimer: This prediction is for informational purposes only and should not be used as a substitute for professional medical advice, diagnosis, or treatment.

Report generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
        temp.write(report_content)
        temp_path = temp.name

    return send_file(temp_path, as_attachment=True, download_name=f"brain_tumor_report_{patient_data['id']}.txt", mimetype='text/plain')


if __name__ == '__main__':
    app.run(debug=True)
