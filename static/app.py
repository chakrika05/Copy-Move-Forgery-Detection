import os
import cv2
import numpy as np
from flask import Flask, request, render_template, redirect, url_for, send_from_directory
from werkzeug.utils import secure_filename
from datetime import datetime
from skimage.feature import blob_dog
from math import sqrt
from scipy import ndimage
import scipy

# Initialize Flask app
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads/'
app.config['OUTPUT_FOLDER'] = 'static/outputs/'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

# Ensure folders exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)

# Global instances of detector and matcher (to avoid recreating)
brisk = cv2.BRISK_create(27)
matcher = cv2.DescriptorMatcher_create(cv2.DescriptorMatcher_BRUTEFORCE_HAMMING)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def sobel_f(im1):
    image = im1.astype(int)
    dx = ndimage.sobel(image, 1)
    dy = ndimage.sobel(image, 0)
    mag = np.hypot(dx, dy)
    mag *= 255.0 / np.max(mag)
    sobel_im1 = np.uint8(mag)
    return sobel_im1

def dog_f(im1_gray):
    blobs_dog = blob_dog(im1_gray, max_sigma=40, threshold=.1)
    blobs_dog[:, 2] = blobs_dog[:, 2] * sqrt(2)
    return blobs_dog

def show_f(blobs_all):
    blob_area = []
    for blob in blobs_all:
        y, x, r = blob
        if 2 * r > 1:
            blob_area.append([y, x, r])
    return blob_area

def detect_forgery(input_path, output_path):
    """
    Run CMFD algorithm on input image and save result to output_path.
    """
    # Read image
    im1 = cv2.imread(input_path)
    if im1 is None:
        return False

    # Step 1: Sobel edge enhancement
    sobel = sobel_f(im1)
    sobel_gray = cv2.cvtColor(sobel, cv2.COLOR_BGR2GRAY)
    im2_gray = cv2.cvtColor(im1, cv2.COLOR_BGR2GRAY)

    # Step 2: DoG blob detection on Sobel image
    blobs_all = dog_f(sobel_gray)
    blobs_list = show_f(blobs_all)

    # Step 3: BRISK keypoints on original grayscale
    key, des = brisk.detectAndCompute(im2_gray, None)
    if des is None or len(key) == 0:
        # No keypoints – just copy original (no forgery marks)
        cv2.imwrite(output_path, im1)
        return True

    # Step 4: For each blob, find keypoints inside and match with outside
    clone1 = im1.copy()
    for b in blobs_list:
        b0y, b0x, b0r = b
        # Draw blob circle
        cv2.circle(clone1, (int(b0x), int(b0y)), int(b0r), (0, 0, 200), 1)

        # Find keypoints inside this blob
        indices_inside = []
        kp_inside = []
        des_inside = []
        for idx, (k, d) in enumerate(zip(key, des)):
            if (k.pt[0] - b0x)**2 + (k.pt[1] - b0y)**2 <= (b0r**2):
                indices_inside.append(idx)
                kp_inside.append(k)
                des_inside.append(d)

        if len(indices_inside) == 0:
            continue

        # Remaining keypoints outside
        kp_outside = [k for i, k in enumerate(key) if i not in indices_inside]
        des_outside = [d for i, d in enumerate(des) if i not in indices_inside]

        if len(kp_outside) == 0:
            continue

        # Match descriptors inside with outside
        nn_matches = matcher.knnMatch(np.array(des_inside), np.array(des_outside), 2)

        matched1 = []  # inside keypoints
        matched2 = []  # outside keypoints
        nn_match_ratio = 0.43
        for m, n in nn_matches:
            if m.distance < nn_match_ratio * n.distance:
                matched1.append(kp_inside[m.queryIdx])
                matched2.append(kp_outside[m.trainIdx])

        # Draw lines for matches
        if len(matched1) >= 4:
            for k1, k2 in zip(matched1, matched2):
                pt1 = (int(k1.pt[0]), int(k1.pt[1]))
                pt2 = (int(k2.pt[0]), int(k2.pt[1]))
                cv2.line(clone1, pt1, pt2, (50, 200, 50), 2)

    # Save result
    cv2.imwrite(output_path, clone1)
    return True

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        # Check if file was uploaded
        if 'file' not in request.files:
            return render_template('index.html', error='No file selected.')
        file = request.files['file']
        if file.filename == '':
            return render_template('index.html', error='No file selected.')
        if not allowed_file(file.filename):
            return render_template('index.html', error='Please upload a PNG, JPG, or JPEG image.')

        # Save uploaded file
        filename = secure_filename(file.filename)
        input_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(input_path)

        # Generate output filename
        base, ext = os.path.splitext(filename)
        output_filename = base + '_output.png'
        output_path = os.path.join(app.config['OUTPUT_FOLDER'], output_filename)

        # Run detection
        success = detect_forgery(input_path, output_path)

        if not success:
            return render_template('index.html', error='Error processing image. Please try another.')

        # Pass both original and output image URLs to template
        return render_template('index.html',
                               original=url_for('static', filename=f'uploads/{filename}'),
                               output=url_for('static', filename=f'outputs/{output_filename}'))

    # GET request: show upload form
    return render_template('index.html')

# Optional route to serve uploaded/output files (though static folder already serves them)
@app.route('/static/<path:filename>')
def serve_static(filename):
    return send_from_directory('static', filename)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)