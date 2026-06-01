#!/usr/bin/env python
"""
Copy-Move Forgery Detection Flask Application
Author: CMFD Team
Description: Web application to detect copy-move forgery in images using advanced computer vision techniques
including Discrete Wavelet Transform (DyWT), SIFT features, G2NN ratio test, and hierarchical clustering
"""

import os
import cv2
import logging
import numpy as np
from flask import Flask, request, render_template, jsonify
from werkzeug.utils import secure_filename
from datetime import datetime
from pathlib import Path
import pywt
import pywt.data
from scipy.spatial import distance
import matplotlib.pyplot as plt
import sys
import random
import matplotlib.colors as cl
import gc
import time

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads/'
app.config['OUTPUT_FOLDER'] = 'static/outputs/'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

# Ensure folders exist
Path(app.config['UPLOAD_FOLDER']).mkdir(parents=True, exist_ok=True)
Path(app.config['OUTPUT_FOLDER']).mkdir(parents=True, exist_ok=True)

# Global variables for the detection algorithm
NO_OF_CHANNELS = 3
G2NN_THRESHOLD = 0.5
MIN_CLUSTER_SIZE_CONTROL = 4
MIN_NO_OF_MATCHES = 16
MIN_DISTANCE = 30  # clustering
G2NN_TO_SHOW = 30

COLOR_IMAGE = []
KP = []
APPROX_IMAGE = []
NOW = ""
DEBUG = ''
LOGS = ''
TABLE = []


def allowed_file(filename):
    """Check if file has allowed extension."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


class ImageChannels():
    def __init__(self):
        self.img_channel_B = []
        self.img_channel_G = []
        self.img_channel_R = []

    def extractRGBValues(self, *args):
        input_image = args[0]

        self.img_channel_B = input_image[:, :, 2]
        self.img_channel_G = input_image[:, :, 1]
        self.img_channel_R = input_image[:, :, 0]

    def getB(self):
        return self.img_channel_B

    def getG(self):
        return self.img_channel_G

    def getR(self):
        return self.img_channel_R

def perform_dwt2(input_image):
    LL, (LH, HL, HH) = pywt.dwt2(input_image, 'db1')
    return {
        'LL': LL,
        'LH': LH,
        'HL': HL,
        'HH': HH
        }

def perform_dywt2(input_image):
    a = pywt.swt2(input_image, 'haar', level=1)
    LL, (LH, HL, HH) = a[0]
    return {
        'LL': LL,
        'LH': LH,
        'HL': HL,
        'HH': HH
        }

def reCreateImage(img_part, img_channel_B, img_channel_G, img_channel_R):
    width, height = img_channel_B.shape
    new_image = np.zeros((width, height, NO_OF_CHANNELS))
    new_image[:, :, 2] = img_channel_B
    new_image[:, :, 1] = img_channel_G
    new_image[:, :, 0] = img_channel_R

    if img_part == "LL":
        return (new_image / 255)
    else:
        return new_image

def convertarray(image, convert):
    height, width, contents = image.shape
    new_image = np.zeros((height, width, contents), convert)
    for i in range(0, height):
        for j in range(0, width):
            for k in range(0, contents):
                new_image[i][j][k] = int(round(((image[i][j][k] - 0.0) / (1.0 - 0.0) * (255 - 0) + 0)))
    return new_image

def clipp(image):
    height, width, contents = image.shape
    for i in range(0, height):
        for j in range(0, width):
            for k in range(0, contents):
                if(image[i][j][k] < 0.0):
                    image[i][j][k] = 0.0
                elif(image[i][j][k] > 1.0):
                    image[i][j][k] = 1.0
    return image

def dywtColor(input_query):
    global NO_OF_CHANNELS
    input_image_RGB = input_query

    imageChannels = ImageChannels()
    imageChannels.extractRGBValues(input_image_RGB)

    wt_output_R = perform_dywt2(imageChannels.getR())
    wt_output_G = perform_dywt2(imageChannels.getG())
    wt_output_B = perform_dywt2(imageChannels.getB())

    redLL = wt_output_R['LL']
    redLH = wt_output_R['LH']
    redHL = wt_output_R['HL']
    redHH = wt_output_R['HH']

    greenLL = wt_output_G['LL']
    greenLH = wt_output_G['LH']
    greenHL = wt_output_G['HL']
    greenHH = wt_output_G['HH']

    blueLL = wt_output_B['LL']
    blueLH = wt_output_B['LH']
    blueHL = wt_output_B['HL']
    blueHH = wt_output_B['HH']

    new_img_LL = reCreateImage("LL", blueLL, greenLL, redLL)
    new_img_LH = reCreateImage("LH", blueLH, greenLH, redLH)
    new_img_HL = reCreateImage("HL", blueHL, greenHL, redHL)
    new_img_HH = reCreateImage("HH", blueHH, greenHH, redHH)

    return convertarray(clipp(new_img_LL), np.uint8)

class kp1:
    def __init__(self, x, y):
        self.pt = []
        self.pt.append(x)
        self.pt.append(y)

class cluster_obj:
    def __init__(self, cluster, contentx, contenty, centroid, size):
        self.cluster = cluster
        self.contentx = []
        self.contenty = []
        if type(contentx) is int:
            self.contentx.append(contentx)
        else:
            self.contentx = contentx
        if type(contenty) is int:
            self.contenty.append(contenty)
        else:
            self.contenty = contenty
        self.size = size
        self.centroid = centroid

def initialize_clustering():
    global TABLE
    global THRESHOLD
    global kp
    kp = []
    THRESHOLD = 0
    TABLE = []
    TABLE.append([])

def heirarchyCluster(kp, local_THRESHOLD):
    global TABLE
    global THRESHOLD
    initialize_clustering()
    THRESHOLD = local_THRESHOLD
    emptyTable(len(kp))
    createClusters(kp)
    buildClusteringTable(kp)
    while(True):
        minimum_distance = minimumDistance()
        if(minimum_distance['minimum_distance'] > THRESHOLD or len(TABLE) == 2):
            vector = TABLE[0]
            freeMemory(vector)
            return vector
        ith = minimum_distance['i']
        jth = minimum_distance['j']
        cluster = mergeCluster(TABLE[ith][0], TABLE[0][jth])
        updateTable(cluster, minimum_distance)

def createClusters(kp):
    global TABLE
    len_of_kp = len(kp)
    for i in range(0, len_of_kp):
        kpx = kp[i].pt[0]
        kpy = kp[i].pt[1]
        key_points = [kpx, kpy]
        x1 = kp[i].pt[0]
        y1 = kp[i].pt[1]
        cluster = cluster_obj(None, x1, y1, key_points, 1)
        TABLE[i+1].append(cluster)
        TABLE[0].append(cluster)

def buildClusteringTable(kp):
    global TABLE
    len_of_kp = len(kp)
    for i in range(1, len_of_kp+1):
        for j in range(1, len_of_kp+1):
            if(i == j):
                dist = sys.maxsize
            else:
                dist = distance.euclidean(kp[i-1].pt, kp[j-1].pt)
            TABLE[i].append(dist)

def updateTable(cluster, minimumDistance):
    global TABLE
    removeClusterFromTable(minimumDistance['i'], minimumDistance['j'])
    length_of_table = len(TABLE)
    array = []

    TABLE[0].append(cluster)
    array.append(cluster)
    for i in range(1, length_of_table):
        dist = distance.euclidean(TABLE[i][0].centroid, cluster.centroid)
        TABLE[i].append(dist)
        array.append(dist)
    array.append(sys.maxsize)
    TABLE.append(array)

def minimumDistance():
    global TABLE
    x = -1
    y = -1
    length = len(TABLE)
    minimum_distance = sys.maxsize
    for i in range(1, length):
        for j in range(1, i):
            if TABLE[i][j] <= minimum_distance:
                minimum_distance = TABLE[i][j]
                x = i
                y = j
    return {
        'minimum_distance': minimum_distance,
        'i': x,
        'j': y
        }

def mergeCluster(cluster1, cluster2):
    global TABLE
    cluster_centroid = []

    contentx = []
    contenty = []

    cluster1x_array = np.asarray(cluster1.contentx)
    cluster1y_array = np.asarray(cluster1.contenty)
    cluster1_size = cluster1x_array.size

    cluster2x_array = np.asarray(cluster2.contentx)
    cluster2y_array = np.asarray(cluster2.contenty)
    cluster2_size = cluster2x_array.size

    for i in range(0, cluster1_size):
        contentx.append(cluster1x_array[i])
        contenty.append(cluster1y_array[i])
    for j in range(0, cluster2_size):
        contentx.append(cluster2x_array[j])
        contenty.append(cluster2y_array[j])

    size_of_content_cluster1 = cluster1.size
    size_of_content_cluster2 = cluster2.size
    size_of_content_cluster = size_of_content_cluster1 + size_of_content_cluster2
    c1_x = cluster1.centroid[0] * size_of_content_cluster1
    c2_x = cluster2.centroid[0] * size_of_content_cluster2
    c1_y = cluster1.centroid[1] * size_of_content_cluster1
    c2_y = cluster2.centroid[1] * size_of_content_cluster2

    cluster_centroidx = (c1_x + c2_x) / size_of_content_cluster
    cluster_centroidy = (c1_y + c2_y) / size_of_content_cluster

    cluster_centroid.append(cluster_centroidx)
    cluster_centroid.append(cluster_centroidy)
    new_cluster = cluster_obj(None, contentx, contenty, cluster_centroid, size_of_content_cluster)

    cluster1 = None
    cluster2 = None
    del cluster2
    del cluster1
    gc.collect()
    return new_cluster

def emptyTable(m):
    global TABLE
    for i in range(0, m):
        TABLE.append([])
    TABLE[0].append(None)

def removeClusterFromTable(i, j):
    global TABLE
    if(i < j):
        temp = i
        i = j
        j = temp
    del TABLE[i]
    del TABLE[j]
    for row in TABLE:
        del row[i]
        del row[j]
    return TABLE

def freeMemory(vector):
    global TABLE
    TABLE = None
    del TABLE
    for i in range(1, len(vector)):
        vector[i].cluster = None
    gc.collect()

class temp_obj:
    def __init__(self, object, i):
        self.description = object.description
        self.key_coordinates = object.key_coordinates
        self.reference_coordinates = object.reference_coordinates

    def getKeyPoint(self):
        return self.description

    def getDescription(self):
        return self.description

class desc_obj:
    def __init__(self, description, key_coordinates, reference_coordinates=None):
        self.description = description
        self.key_coordinates = key_coordinates
        self.reference_coordinates = reference_coordinates

    def getDescription(self):
        return self.description

def sort1(vector_object):
    vector_object = sorted(vector_object, key=lambda x: x.getDescription())
    return vector_object

def g2nn1(description):
    global LOGS
    global COLOR_IMAGE
    global KP
    global G2NN_THRESHOLD

    len_description = len(description)
    description_object = []
    all_distance_keypoint = []

    for i in range(0, len_description):  # adding all the description or key points in an array
        description_object.append(desc_obj(description[i], KP[i], None))

    for i in range(0, len_description):  # taking euclidean distance of all points
        distance_keypoint = []
        for j in range(0, len_description):
            if i != j:
               dist = distance.euclidean(description_object[i].description, description_object[j].description)  # computing euclidean distance
               distance_keypoint.append(desc_obj(dist, description_object[i].key_coordinates, description_object[j].key_coordinates))
        distance_keypoint = sort1(distance_keypoint)
        linear_all_distance_keypoint = []
        dummy = []
        for j in range(0, len(distance_keypoint)-1):  # checking with threshold value
            if(distance_keypoint[j+1].description != 0):
                if(distance_keypoint[j].description / distance_keypoint[j+1].description > G2NN_THRESHOLD):
                    if(j == 0):
                        break
                    for x in range(0, j+1):  # adding data in all_distance keypoint
                        linear_all_distance_keypoint.append(distance_keypoint[x])
                    dummy = distance_keypoint[0:j+1]
                    all_distance_keypoint.append(dummy)
                    break
    small_kp = []
    for x in range(0, len(all_distance_keypoint)):
        for y in range(0, len(all_distance_keypoint[x])):
            if all_distance_keypoint[x][y].key_coordinates not in small_kp:
                small_kp.append(all_distance_keypoint[x][y].key_coordinates)
            if all_distance_keypoint[x][y].reference_coordinates not in small_kp:
                small_kp.append(all_distance_keypoint[x][y].reference_coordinates)
    KP = small_kp
    LOGS = LOGS + "LEN of kp in g2nn=" + str(len(KP)) + "\n"

    return all_distance_keypoint

def performDywt2(input_image):
    a = pywt.swt2(input_image, 'haar', level=1, start_level=0)
    LL, (LH, HL, HH) = a[0]
    LL = LL / 255
    return {
        'LL': LL,
        'LH': LH,
        'HL': HL,
        'HH': HH
        }

def performSift(approx_image):
    global DEBUG
    global APPROX_IMAGE
    global KP
    global COLOR_IMAGE
    global LOGS
    sift = cv2.SIFT_create()
    kp, desc = sift.detectAndCompute(approx_image, None)
    KP = kp
    LOGS += "length of original keypoint=" + str(len(kp)) + "\n"
    APPROX_IMAGE = approx_image
    return desc

def buildTable(descriptor, kp):
    global COLOR_IMAGE
    global APPROX_IMAGE
    (image_width, image_height) = APPROX_IMAGE.shape
    length_of_descriptor = len(descriptor)
    TABLE = np.zeros((image_width, image_height), np.int8)
    TABLE1 = np.zeros((image_width, image_height), np.int8)
    TABLE2 = np.zeros((image_width, image_height), np.int8)
    TABLE = TABLE.tolist()
    TABLE1 = TABLE1.tolist()
    TABLE2 = TABLE2.tolist()
    for i in range(0, length_of_descriptor):
        descriptor_i = len(descriptor[i])
        for j in range(0, descriptor_i):
            
            x_matched = int(descriptor[i][j].key_coordinates.pt[0])
            y_matched = int(descriptor[i][j].key_coordinates.pt[1])

            # boundary check
            if x_matched >= image_width or y_matched >= image_height or x_matched < 0 or y_matched < 0:
                continue    

            TABLE[x_matched][y_matched] = descriptor[i][j].key_coordinates  # matched
            x_ref = int(descriptor[i][j].reference_coordinates.pt[0])
            y_ref = int(descriptor[i][j].reference_coordinates.pt[1])
            
            if x_ref >= image_width or y_ref >= image_height or x_ref < 0 or y_ref < 0:
                continue
            
            TABLE[x_ref][y_ref] = descriptor[i][j].reference_coordinates  # reference

            x1 = x_ref
            y1 = y_matched
            x2 = x_matched
            y2 = y_ref

            if x2 < x1:
                temp = x1
                x1 = x2
                x2 = temp
                temp = y1
                y1 = y2
                y2 = temp

            TABLE1[x1][y1] = True
            TABLE2[x2][y2] = True

    return TABLE, TABLE1, TABLE2

def checkClusters(TABLE, TABLE1, TABLE2, cluster1, cluster2, matched_kp=None):
    count = 0
    gc.collect()
    matched_kp = []
    full_cluster1 = []
    full_cluster2 = []
    for i in range(0, cluster1.size):
        for j in range(0, cluster2.size):
            x1 = int(cluster1.contentx[i])
            y1 = int(cluster2.contenty[j])
            x2 = int(cluster2.contentx[j])
            y2 = int(cluster1.contenty[i])

            if x2 < x1:
                temp = x1
                x1 = x2
                x2 = temp
                temp = y1
                y1 = y2
                y2 = temp
            full_cluster1.append(TABLE[x1][y2])
            full_cluster2.append(TABLE[x2][y1])
            if TABLE1[x1][y1] == True:
                if TABLE2[x2][y2] == True:
                    if TABLE[x1][y2] not in matched_kp:
                        matched_kp.append(TABLE[x1][y2])
                    if TABLE[x2][y1] not in matched_kp:
                        matched_kp.append(TABLE[x2][y1])
                    count += 1

    return matched_kp, count, full_cluster1, full_cluster2

def convertIntoXnY_Array():
    global KP
    global APPROX_IMAGE
    image_width, image_height = APPROX_IMAGE.shape
    k = []
    keypoint_map_tabl = np.zeros((image_width, image_height), np.int8)
    keypoint_map_table = keypoint_map_tabl.tolist()

    for i in range(0, len(KP)):
        x = int(KP[i].pt[0])
        y = int(KP[i].pt[1])

        if x >= image_width or y >= image_height or x < 0 or y < 0:
            continue

        keypoint_map_table[x][y] = KP[i]
        k.append(kp1(x, y))
    return k

def drawClusters(image, vector, table, table1, table2):
    """Draw clusters on the provided **image** and return matched keypoints and annotated copy.

    The original implementation used a global `COLOR_IMAGE` which sometimes ended up
    being a non-array (e.g. an empty list) when an exception was raised earlier.  This
    made `cv2.drawKeypoints` blow up with a confusing error about the image argument.

    By passing the image explicitly and validating it here we make the behaviour
    deterministic and easier to debug.  We also filter the `final_keypoint` list so
    that only actual ``cv2.KeyPoint`` instances are passed to OpenCV.
    """
    global LOGS

    # sanity checks
    if not isinstance(image, np.ndarray):
        raise ValueError(f"drawClusters received invalid image type: {type(image)}")

    matched_kp = []
    image_name = 1
    count = 0
    s = ""
    f1 = []
    f2 = []
    final_keypoint = []
    cluster = []

    for i in range(1, len(vector) - 1):
        if vector[i].size > MIN_CLUSTER_SIZE_CONTROL:
            for j in range(i + 1, len(vector)):
                if vector[i].size > MIN_CLUSTER_SIZE_CONTROL:
                    matched, count, full_cluster1, full_cluster2 = checkClusters(
                        table, table1, table2, vector[i], vector[j], matched_kp
                    )
                if count >= MIN_NO_OF_MATCHES:
                    LOGS += f"cluster1.size={vector[i].size}\n"
                    LOGS += f"cluster2.size={vector[j].size}\n"
                    LOGS += f"matches found in clusters={count}\n"
                    cluster.extend(full_cluster1)
                    cluster.extend(full_cluster2)
                    final_keypoint.extend(full_cluster1)
                    final_keypoint.extend(full_cluster2)
                    f1.extend(full_cluster1)
                    f2.extend(full_cluster2)
                    s += f"{image_name}={count}\n"
                    image_name += 1
                matched = []

    # remove any non-KeyPoint objects before calling OpenCV
    filtered_kp = [kp for kp in final_keypoint if isinstance(kp, cv2.KeyPoint)]

    # if there are no valid keypoints just return a copy of the original image
    if len(filtered_kp) == 0:
        return f1, f2, image.copy()

    img = cv2.drawKeypoints(
        image, filtered_kp, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    )
    return f1, f2, img.copy()

def drawLinesOnImage(f1, f2, cluster_img):
    # ensure the provided image is valid
    if not isinstance(cluster_img, np.ndarray):
        raise ValueError(f"drawLinesOnImage received invalid image type: {type(cluster_img)}")

    img = cluster_img
    # if there are no matched points just return the original image
    if len(f1) == 0 or len(f2) == 0:
        return img

    for i in range(0, len(f1), 2):
        cv2.line(
            img,
            (int(f1[i].pt[0]), int(f1[i].pt[1])),
            (int(f2[i].pt[0]), int(f2[i].pt[1])),
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )
    return img

def initialize_detection():
    global COLOR_IMAGE
    global KP
    global LOGS
    global APPROX_IMAGE
    global NOW
    global DEBUG
    COLOR_IMAGE = []
    KP = []
    LOGS = ""
    APPROX_IMAGE = []
    NOW = ""
    DEBUG = ''


def detect_forgery(input_path, output_path):
    """
    Run advanced CMFD (Copy-Move Forgery Detection) algorithm on input image.
    Returns tuple: (success: bool, message: str)
    """
    try:
        initialize_detection()

        # Read image
        COLOR_IMAGE = cv2.imread(input_path, 1)
        if COLOR_IMAGE is None:
            return False, "Could not load image. Ensure it's a valid image file."

        if COLOR_IMAGE.size == 0:
            return False, "Image is empty or corrupted."

        # Resize if too large for processing efficiency
        height, width = COLOR_IMAGE.shape[:2]
        if width > 1600 or height > 1200:
            scale = min(1600/width, 1200/height)
            COLOR_IMAGE = cv2.resize(COLOR_IMAGE, (int(width*scale), int(height*scale)))
            logger.info(f"Image resized to {int(width*scale)}x{int(height*scale)}")

        # Convert to grayscale for processing
        image = cv2.imread(input_path, 0)
        if image is None:
            return False, "Could not load image in grayscale."

        # Step 1: DyWT Color processing
        logger.info("Starting DyWT color processing...")
        dywt_color = dywtColor(COLOR_IMAGE)

        # Step 2: DyWT2 processing
        logger.info("Starting DyWT2 processing...")
        image_dywt2 = performDywt2(image)

        # Step 3: SIFT feature extraction
        logger.info("Starting SIFT feature extraction...")
        desc = performSift(image)

        if desc is None or len(desc) == 0:
            logger.info("No SIFT descriptors found")
            cv2.imwrite(output_path, COLOR_IMAGE)
            return True, "No features detected in image."

        # Step 4: G2NN ratio test
        logger.info("Starting G2NN ratio test...")
        g2nn_output = g2nn1(desc)

        if len(KP) == 0:
            logger.info("No keypoints after G2NN")
            cv2.imwrite(output_path, COLOR_IMAGE)
            return True, "No suspicious patterns detected after filtering."

        # Step 5: Build tables
        logger.info("Building feature tables...")
        table, table1, table2 = buildTable(g2nn_output, KP)

        # Step 6: Hierarchical clustering
        logger.info("Starting hierarchical clustering...")
        k = convertIntoXnY_Array()
        vector = heirarchyCluster(k, MIN_DISTANCE)

        # Step 7: Draw clusters and matches
        logger.info("Drawing clusters and matches...")
        try:
            # pass the current colour image explicitly and allow drawClusters to validate it
            f1, f2, cluster_img = drawClusters(
                COLOR_IMAGE, vector=vector, table=table, table1=table1, table2=table2
            )
        except Exception as inner_exc:
            logger.error(f"Error while drawing clusters: {inner_exc}")
            return False, f"Error during advanced analysis: {inner_exc}"

        # Step 8: Draw lines between matched keypoints
        logger.info("Drawing connection lines...")
        result_img = drawLinesOnImage(f1, f2, cluster_img)

        # Save result
        cv2.imwrite(output_path, result_img)

        # Determine if forgery was detected
        total_matches = len(f1) + len(f2)
        if total_matches > 0:
            return True, f"Potential forgery detected! Found {total_matches} suspicious matches."
        else:
            return True, "Analysis complete. No conclusive forgery patterns found."

    except Exception as e:
        logger.error(f"Error in advanced forgery detection: {str(e)}")
        return False, f"Error during advanced analysis: {str(e)}"


@app.route('/', methods=['GET', 'POST'])
def index():
    """Main route for upload and detection."""
    if request.method == 'POST':
        try:
            # Validate file upload
            if 'file' not in request.files:
                return render_template('index.html', error='No file was uploaded.')
            
            file = request.files['file']
            
            if file.filename == '':
                return render_template('index.html', error='No file selected. Please choose an image.')
            
            if not allowed_file(file.filename):
                return render_template('index.html', 
                    error='Invalid file format. Please upload PNG, JPG, or JPEG images.')

            # Save uploaded file with timestamp to avoid collisions
            filename = secure_filename(file.filename)
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_')
            filename_with_timestamp = timestamp + filename
            
            input_path = os.path.join(app.config['UPLOAD_FOLDER'], filename_with_timestamp)
            file.save(input_path)
            
            # Validate uploaded file
            if os.path.getsize(input_path) == 0:
                return render_template('index.html', error='Uploaded file is empty.')

            # Generate output filename
            base, ext = os.path.splitext(filename_with_timestamp)
            output_filename = base + '_output.png'
            output_path = os.path.join(app.config['OUTPUT_FOLDER'], output_filename)

            # Run forgery detection
            logger.info(f"Processing image: {filename}")
            success, message = detect_forgery(input_path, output_path)

            if not success:
                return render_template('index.html', error=message)

            # Return results
            original_url = f'static/uploads/{filename_with_timestamp}'
            output_url = f'static/outputs/{output_filename}'
            
            logger.info(f"Detection success for: {filename}")
            return render_template('index.html',
                                   original=original_url,
                                   output=output_url,
                                   message=message,
                                   success=True)

        except Exception as e:
            logger.error(f"Route error: {str(e)}")
            return render_template('index.html', error='An unexpected error occurred. Please try again.')

    # GET request: show upload form
    return render_template('index.html')


@app.errorhandler(413)
def request_entity_too_large(error):
    """Handle file too large error."""
    return render_template('index.html', 
        error='File is too large. Maximum size is 16MB.'), 413


@app.errorhandler(500)
def internal_error(error):
    """Handle internal server errors."""
    logger.error(f"Internal error: {str(error)}")
    return render_template('index.html', 
        error='Server error occurred. Please try again later.'), 500


if __name__ == '__main__':
    # For production, use a WSGI server like Gunicorn
    # gunicorn -w 4 -b 0.0.0.0:5000 app:app
    app.run(debug=False, host='0.0.0.0', port=5000)
