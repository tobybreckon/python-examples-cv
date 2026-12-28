##########################################################################

# Example : performs YOLO (v3 or YOLOX) object detection from a video file
# specified on the command line (e.g. python FILE.py video_file) or from an
# attached web camera

# Author : Toby Breckon, toby.breckon@durham.ac.uk

# Copyright (c) 2019 Toby Breckon, Durham University, UK
# License : LGPL - http://www.gnu.org/licenses/lgpl.html

# Implements the You Only Look Once (YOLO) object detection architecture in:
# Redmon, J., & Farhadi, A. (2018). Yolov3: An incremental improvement.
# arXiv:1804.02767. - https://pjreddie.com/media/files/papers/YOLOv3.pdf

# This code: significant portions based in part on the tutorial and
# example available at:
# https://www.learnopencv.com/deep-learning-based-object-detection-using-yolov3-with-opencv-python-c/
# https://github.com/spmallick/learnopencv/blob/master/ObjectDetection-YOLO/object_detection_yolo.py
# under LICENSE:
# https://github.com/spmallick/learnopencv/blob/master/ObjectDetection-YOLO/LICENSE

# To use first download the following files:

# https://data.pjreddie.com/files/yolov3.weights (OpenCV 4.x)
# https://github.com/pjreddie/darknet/blob/master/cfg/yolov3.cfg?raw=true (4.x)
# (OpenCV 5.x):
# https://huggingface.co/opencv/opencv_contribution/resolve/main/yolov3/yolov3.onnx
# https://github.com/pjreddie/darknet/blob/master/data/coco.names?raw=true

# and to also use the YOLOX model (option: --model yolox) as decribed in:
# YOLOX: Exceeding YOLO Series in 2021 - Zheng Ge, Songtao Liu, Feng Wang,
# Zeming Li, Jian Sun - https://arxiv.org/abs/2107.08430

# https://github.com/opencv/opencv_zoo/raw/main/models/object_detection_yolox/object_detection_yolox_2022nov.onnx
# (+ the smaller files in the models/ sub-directory of this repository, which
# allow this model to run on the GPU with OpenCV 5.x)

##########################################################################

import cv2
import argparse
import sys
import math
import numpy as np

##########################################################################

keep_processing = True

# parse command line arguments for camera ID or video file, and YOLO files
parser = argparse.ArgumentParser(
    description='Perform ' +
    sys.argv[0] +
    ' example operation on incoming camera/video image')
parser.add_argument(
    "-c",
    "--camera_to_use",
    type=int,
    help="specify camera to use",
    default=0)
parser.add_argument(
    "-r",
    "--rescale",
    type=float,
    help="rescale image by this factor",
    default=1.0)
parser.add_argument(
    "-s",
    "--set_resolution",
    type=int,
    nargs=2,
    help='override default camera resolution as W H')
parser.add_argument(
    "-fs",
    "--fullscreen",
    action='store_true',
    help="run in full screen mode")
parser.add_argument(
    "-use",
    "--target",
    type=str,
    choices=['cpu', 'gpu', 'opencl'],
    help="select computational backend",
    default='gpu')
parser.add_argument(
    'video_file',
    metavar='video_file',
    type=str,
    nargs='?',
    help='specify optional video file')
parser.add_argument(
    "-cl",
    "--class_file",
    type=str,
    help="list of classes",
    default='coco.names')
parser.add_argument(
    "-m",
    "--model",
    type=str,
    choices=['yolov3', 'yolox'],
    help="select YOLO model variant",
    default='yolov3')
parser.add_argument(
    "-w",
    "--weights_file",
    type=str,
    help="network weights (default: as per model variant)")
parser.add_argument(
    "-cf",
    "--config_file",
    type=str,
    help="network config (only for yolov3 with OpenCV 4.x)",
    default='yolov3.cfg')

args = parser.parse_args()

# OpenCV 5.x no longer supports Darknet (.cfg / .weights) models, hence use
# ONNX format for YOLOv3 instead (YOLOX is always in ONNX format)

use_opencv5 = (int(cv2.__version__.split(".")[0]) >= 5)
use_darknet = ((args.model == 'yolov3') and not (use_opencv5))

# for YOLOX with OpenCV 5.x use a version where all layers are supported on the
# GPU (reads weights from the original file, which 4.x does not support)

if (args.weights_file is None):
    args.weights_file = {'yolov3': ('yolov3.weights' if use_darknet
                                    else 'yolov3.onnx'),
                         'yolox': ('models/object_detection_yolox_2022nov_gpu'
                                   + '.onnx' if use_opencv5 else
                                   'object_detection_yolox_2022nov.onnx')
                         }[args.model]

##########################################################################
# dummy on trackbar callback function


def on_trackbar(val):
    return

#####################################################################
# Draw the predicted bounding box on the specified image
# image: image detection performed on
# class_name: string name of detected object_detection
# left, top, right, bottom: rectangle parameters for detection
# colour: to draw detection rectangle in


def drawPred(image, class_name, confidence, left, top, right, bottom, colour):
    # Draw a bounding box.
    cv2.rectangle(image, (left, top), (right, bottom), colour, 3)

    # construct label
    label = '%s:%.2f' % (class_name, confidence)

    # Display the label at the top of the bounding box
    labelSize, baseLine = cv2.getTextSize(
        label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    top = max(top, labelSize[1])
    cv2.rectangle(
        image,
        (left,
         top -
         round(
             1.5 *
             labelSize[1])),
        (left +
         round(
             1.5 *
             labelSize[0]),
            top +
            baseLine),
        (255,
         255,
         255),
        cv2.FILLED)
    cv2.putText(image, label, (left, top),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 1)

#####################################################################
# Remove the bounding boxes with low confidence using non-maxima suppression
# image: image detection performed on
# results: output from YOLO CNN network as [boxes, class scores] with boxes as
#          (left, top, right, bottom) in the range 0 -> 1
# threshold_confidence: threshold on keeping detection
# threshold_nms: threshold used in non maximum suppression


def postprocess(image, results, threshold_confidence, threshold_nms):
    frameHeight = image.shape[0]
    frameWidth = image.shape[1]

    # Scan through all the bounding boxes output from the network and..
    # 1. keep only the ones with high confidence scores.
    # 2. assign the box class label as the class with the highest score.
    # 3. construct a list of bounding boxes, class labels and confidence scores

    classIds = []
    confidences = []
    boxes = []
    all_boxes = results[0].reshape(-1, 4)
    all_scores = results[1].reshape(len(all_boxes), -1)
    for box, scores in zip(all_boxes, all_scores):
        classId = np.argmax(scores)
        confidence = scores[classId]
        if confidence > threshold_confidence:
            left = int(box[0] * frameWidth)
            top = int(box[1] * frameHeight)
            width = int((box[2] - box[0]) * frameWidth)
            height = int((box[3] - box[1]) * frameHeight)
            classIds.append(classId)
            confidences.append(float(confidence))
            boxes.append([left, top, width, height])

    # Perform non maximum suppression to eliminate redundant overlapping boxes
    # with lower confidences
    classIds_nms = []
    confidences_nms = []
    boxes_nms = []

    indices = cv2.dnn.NMSBoxes(
        boxes,
        confidences,
        threshold_confidence,
        threshold_nms)
    for i in indices:
        classIds_nms.append(classIds[i])
        confidences_nms.append(confidences[i])
        boxes_nms.append(boxes[i])

    # return post processed lists of classIds, confidences and bounding boxes
    return (classIds_nms, confidences_nms, boxes_nms)

##########################################################################
# Run YOLOv3 on an image, returning [boxes, class scores] with boxes as
# (left, top, right, bottom) in the range 0 -> 1
# net: an OpenCV DNN module network object
# image: image to perform detection on


def forward_yolov3(net, image):
    # create a 4D tensor (OpenCV 'blob') from image frame (pixels scaled
    # 0->1, image resized, BGR -> RGB)
    tensor = cv2.dnn.blobFromImage(
        image, 1 / 255, (416, 416), [0, 0, 0], swapRB=True, crop=False)

    # set the input to the CNN network
    net.setInput(tensor)

    # runs forward inference to get output of the final output layers
    if not (use_darknet):
        return net.forward(['boxes', 'confs'])

    # Darknet version: each detection is (centre x, centre y, width, height,
    # objectness, class scores ...) so convert box centre + size to corners
    detections = np.vstack(net.forward(net.getUnconnectedOutLayersNames()))
    centre, box_size = detections[:, 0:2], detections[:, 2:4]
    boxes = np.hstack((centre - box_size / 2, centre + box_size / 2))
    return [boxes, detections[:, 5:]]

##########################################################################
# Run YOLOX on an image, returning [boxes, class scores] as per YOLOv3 above


def forward_yolox(net, image, size=640):
    # resize image to fit within network input size, preserving the aspect
    # ratio, by padding the right / bottom of the image with grey
    height, width = image.shape[:2]
    scale = min(size / height, size / width)
    resized = cv2.resize(image, (int(width * scale), int(height * scale)))
    padded = np.full((size, size, 3), 114, np.uint8)
    padded[:resized.shape[0], :resized.shape[1]] = resized

    # N.B. pixels are not scaled for this network
    net.setInput(cv2.dnn.blobFromImage(padded, swapRB=True))
    detections = net.forward()[0]

    # YOLOX is "anchor free" - each output is relative to one cell of a grid
    # over the image, for each of 3 grids with cells of 8, 16 and 32 pixels
    cells = []
    strides = []
    for stride in (8, 16, 32):
        n = size // stride
        y, x = np.mgrid[0:n, 0:n]
        cells.append(np.stack((x, y), axis=2).reshape(-1, 2))
        strides.append(np.full((n * n, 1), stride))
    cells = np.concatenate(cells)
    strides = np.concatenate(strides)

    # hence convert to box centre + size in pixels, and then to box corners
    # in the range 0 -> 1 with respect to the original image
    centre = (detections[:, 0:2] + cells) * strides
    box_size = np.exp(detections[:, 2:4]) * strides
    boxes = np.hstack((centre - box_size / 2, centre + box_size / 2))
    boxes = boxes / (scale * np.array([width, height, width, height]))

    # overall score = probability of any object x probability of each class
    return [boxes, detections[:, 4:5] * detections[:, 5:]]

##########################################################################

# define video capture object


try:
    # to use a non-buffered camera stream (via a separate thread)

    if not (args.video_file):
        import camera_stream
        cap = camera_stream.CameraVideoStream()
    else:
        cap = cv2.VideoCapture()  # not needed for video files

except BaseException:
    # if not then just use OpenCV default

    print("INFO: camera_stream class not found - camera input may be buffered")
    cap = cv2.VideoCapture()

##########################################################################

# init YOLO CNN object detection model

confThreshold = 0.5  # Confidence threshold
nmsThreshold = 0.4   # Non-maximum suppression threshold

# Load names of classes from file

classesFile = args.class_file
classes = None
with open(classesFile, 'rt') as f:
    classes = f.read().rstrip('\n').split('\n')

# load the network from file

if (use_darknet):
    net = cv2.dnn.readNetFromDarknet(args.config_file, args.weights_file)
else:
    net = cv2.dnn.readNetFromONNX(args.weights_file)

# set up compute target as one of [GPU, OpenCL, CPU]

if ((args.target == 'gpu')
        and (cv2.cuda.getCudaEnabledDeviceCount() > 0)):
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
elif (args.target == 'opencl'):
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_DEFAULT)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_OPENCL)
else:
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_DEFAULT)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

# confirm the backend in use, as OpenCV uses the CPU instead if the one that is
# requested is not available or does not support all of the model (OpenCV 5.x)

backend_in_use = args.target.upper()

if (((args.target == 'gpu') and (cv2.cuda.getCudaEnabledDeviceCount() < 1))
        or ((args.target == 'opencl') and not (cv2.ocl.haveOpenCL()))):
    backend_in_use = "CPU (" + backend_in_use + " not available)"

elif ((args.target != 'cpu') and (hasattr(net, 'finalizeNet'))):

    # OpenCV 5.x only adds these layers to the model when it runs on the CPU

    net.finalizeNet()
    if (net.getLayersCount('TransformLayout') > 0):
        backend_in_use = ("CPU (" + backend_in_use
                          + " not fully supported for this model)")

print("INFO: backend in use :", backend_in_use)

##########################################################################

# define display window name + trackbar

window_name = args.model + ' object detection: ' + args.weights_file
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
trackbarName = 'reporting confidence > (x 0.01)'
cv2.createTrackbar(trackbarName, window_name, 70, 100, on_trackbar)

##########################################################################

# if command line arguments are provided try to read video_name
# otherwise default to capture from attached camera

if (((args.video_file) and (cap.open(str(args.video_file))))
        or (cap.open(args.camera_to_use))):

    # create window by name (as resizable)
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    # override default camera resolution

    if (args.set_resolution is not None):
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.set_resolution[1])
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.set_resolution[0])

    while (keep_processing):

        # start a timer (to see how long processing and display takes)
        start_t = cv2.getTickCount()

        # if camera /video file successfully open then read frame
        if (cap.isOpened):
            ret, frame = cap.read()

            # when we reach the end of the video (file) exit cleanly
            if (ret == 0):
                keep_processing = False
                continue

            # rescale if specified
            if (args.rescale != 1.0):
                frame = cv2.resize(
                    frame, (0, 0), fx=args.rescale, fy=args.rescale)

        # perform detection using the selected network
        if (args.model == 'yolox'):
            results = forward_yolox(net, frame)
        else:
            results = forward_yolov3(net, frame)

        # remove the bounding boxes with low confidence
        confThreshold = cv2.getTrackbarPos(trackbarName, window_name) / 100
        classIDs, confidences, boxes = postprocess(
            frame, results, confThreshold, nmsThreshold)

        # draw resulting detections on image
        for detected_object in range(0, len(boxes)):
            box = boxes[detected_object]
            left = box[0]
            top = box[1]
            width = box[2]
            height = box[3]
            drawPred(frame,
                     classes[classIDs[detected_object]],
                     confidences[detected_object],
                     left,
                     top,
                     left + width,
                     top + height,
                     (255,
                      178,
                      50))

        # stop the timer and convert to ms. (to see how long processing takes

        stop_t = ((cv2.getTickCount() - start_t) /
                  cv2.getTickFrequency()) * 1000

        # Display efficiency information

        label = ('Inference time: %.2f ms' % stop_t) + \
            (' (Framerate: %.2f fps' % (1000 / stop_t)) + ')'
        cv2.putText(frame, label, (0, 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255))

        # display image
        cv2.imshow(window_name, frame)
        cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN,
                              cv2.WINDOW_FULLSCREEN & args.fullscreen)

        # start the event loop + detect specific key strokes
        # wait 40ms or less depending on processing time taken (i.e. 1000ms /
        # 25 fps = 40 ms)
        key = cv2.waitKey(max(2, 40 - int(math.ceil(stop_t)))) & 0xFF

        # if user presses "x" then exit  / press "f" for fullscreen display
        if (key == ord('x')):
            keep_processing = False
        elif (key == ord('f')):
            args.fullscreen = not (args.fullscreen)

    # close all windows
    cv2.destroyAllWindows()

else:
    print("No video file specified or camera connected.")

##########################################################################
