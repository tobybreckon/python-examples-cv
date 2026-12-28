#####################################################################

# Example : SIFT / SURF or ORB feature point detection and matching
# from a video file specified on the command line (e.g. python FILE.py
# video_file) or from an attached web camera (default to SURF or ORB)

# N.B. use mouse to select region

# Author : Toby Breckon, toby.breckon@durham.ac.uk

# Copyright (c) 2016-2024 Toby Breckon
#                       Computer Science, Durham University, UK
# License : LGPL - http://www.gnu.org/licenses/lgpl.html

# based in part on tutorial at:
# http://docs.opencv.org/3.0-beta/doc/py_tutorials/py_feature2d/py_matcher/py_matcher.html#matcher

#####################################################################

import cv2
import argparse
import sys
import math
import numpy as np

#####################################################################

keep_processing = True

# parse command line arguments for camera ID or video file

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
    'video_file',
    metavar='video_file',
    type=str,
    nargs='?',
    help='specify optional video file')
args = parser.parse_args()

#####################################################################

selection_in_progress = False  # support interactive region selection

compute_object_position_via_homography = False  # compute homography H ?
transform_image_via_homography = False  # transform whole image via H
use_magsac = False  # use MAGSAC++ (not RANSAC) to compute H
show_ellipse_fit = False  # show ellipse fitted to matched points
show_detection_only = False  # show detction of points only
MIN_MATCH_COUNT = 10  # number of matches to compute homography

#####################################################################

# select a region using the mouse

boxes = []
current_mouse_position = np.ones(2, dtype=np.int32)


def on_mouse(event, x, y, flags, params):

    global boxes
    global selection_in_progress

    current_mouse_position[0] = x
    current_mouse_position[1] = y

    if event == cv2.EVENT_LBUTTONDOWN:
        boxes = []
        # print 'Start Mouse Position: '+str(x)+', '+str(y)
        sbox = [x, y]
        selection_in_progress = True
        boxes.append(sbox)

    elif event == cv2.EVENT_LBUTTONUP:
        # print 'End Mouse Position: '+str(x)+', '+str(y)
        ebox = [x, y]
        selection_in_progress = False
        boxes.append(ebox)


#####################################################################
# controls

print("** click and drag to select region")
print("")
print("x - exit")
print("d - display detected feature points on live image")
print("e - fit ellipse to matched points")
print("s - switch to SURF features (default: SIFT or ORB)")
print("o - switch to ORB features (default: SIFT or SURF)")
print("l - switch to learned DISK features + LightGlue matcher (OpenCV 5.x)")
print("i - switch (back) to SIFT features")
print("m - toggle between RANSAC and MAGSAC++ (USAC) to compute homography H")
print("h - compute homography H (bounding box shown)")
print("t - transform cropped image region into live image via H")

#####################################################################

# define video capture object

try:
    # to use a non-buffered camera stream (via a separate thread)

    if not (args.video_file):
        import camera_stream
        cap = camera_stream.CameraVideoStream()  # T-API breaks code
    else:
        cap = cv2.VideoCapture()  # not needed for video files
except BaseException:
    # if not then just use OpenCV default

    print("INFO: camera_stream class not found - camera input may be buffered")
    cap = cv2.VideoCapture()

# define display window name

window_name = "Live Camera Input"  # window name
window_name2 = "Feature Matches"  # window name
window_nameSelection = "Selected Features"

# if command line arguments are provided try to read video_name
# otherwise default to capture from attached H/W camera

if (((args.video_file) and (cap.open(str(args.video_file))))
        or (cap.open(args.camera_to_use))):

    # create window by name (note flags for resizable or not)

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.namedWindow(window_name2, cv2.WINDOW_NORMAL)
    cv2.namedWindow(window_nameSelection, cv2.WINDOW_NORMAL)

    # set a mouse callback

    cv2.setMouseCallback(window_name, on_mouse, 0)
    cropped = False

    # create feature point objects

    (major, minor) = cv2.__version__.split(".")[:2]
    if ((int(major), int(minor)) >= (4, 4)):

        # if we have SIFT available then use it (in main branch of OpenCV)

        # Create a SIFT feature object with a Hessian Threshold set to 400
        # if this fails see
        # http://www.pyimagesearch.com/2015/07/16/where-did-sift-and-surf-go-in-opencv-3/

        feature_object = cv2.SIFT_create(400)
        FLANN_INDEX_KDTREE = 1
        index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=1)

    else:

        print("Sorry - SIFT unavailable: falling back to ORB")

        # otherwise fall back to ORB (with Max Features = 800)
        # ORB features - [Rublee et al., 2011 -
        # https://en.wikipedia.org/wiki/Oriented_FAST_and_rotated_BRIEF]

        feature_object = cv2.ORB_create(800)
        # if using ORB points use FLANN object that can handle binary desc's
        # from: https://docs.opencv.org/3.3.0/dc/dc3/tutorial_py_matcher.html
        # N.B. "commented values are recommended as per the docs,
        # but it didn't provide required results in some cases"

        FLANN_INDEX_LSH = 6
        index_params = dict(algorithm=FLANN_INDEX_LSH,
                            table_number=6,  # 12
                            key_size=12,     # 20
                            multi_probe_level=1)  # 2

    # create a Fast Linear Approx. Nearest Neightbours (Kd-tree) object for
    # fast feature matching
    # [ assume this issued from OpenCV 3.1 - issues/5667
    # is fixed in 4.x else just use the slower Brute Force matcher ]
    # summary: python OpenCV bindings issue, ok to use in C++ or OpenCV > 3.1

    if (int(major) >= 4):
        search_params = dict(checks=50)   # or pass empty dictionary
        matcher = cv2.FlannBasedMatcher(index_params, search_params)
    else:
        matcher = cv2.BFMatcher()

    # when using DISK features we instead use a learned matcher (LightGlue)

    use_lightglue = False

    # override default camera resolution

    if (args.set_resolution is not None):
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.set_resolution[1])
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.set_resolution[0])

    print("INFO: input resolution : (",
          int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "x",
          int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), ")")

    while (keep_processing):

        # if video file successfully open then read frame from video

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

        # start a timer (to see how long processing and display takes)

        start_t = cv2.getTickCount()

        # convert to grayscale

        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        #####################################################################

        # select region using the mouse and display it

        if (len(boxes) > 1) and (boxes[0][1] < boxes[1][1]) and (
                boxes[0][0] < boxes[1][0]):

            # obtain cropped region as an image

            crop = frame[boxes[0][1]:boxes[1][1],
                         boxes[0][0]:boxes[1][0]].copy()
            h, w, c = crop.shape   # size of cropped region

            # if region is valid

            if (h > 0) and (w > 0):
                cropped = True

                # detect features and compute associated descriptor vectors

                # (N.B. crop is colour, which DISK can also make use of)

                (keypoints_cropped_region,
                    descriptors_cropped_region) = (
                        feature_object.detectAndCompute(crop, None))

                # display keypoints on the image

                cropped_region_with_features = cv2.drawKeypoints(
                    crop, keypoints_cropped_region, None, (255, 0, 0), 4)

                # display features on cropped region

                cv2.imshow(window_nameSelection, cropped_region_with_features)

            # reset list of boxes so we do this part only once

            boxes = []

        # interactive display of selection box

        if (selection_in_progress):
            top_left = (boxes[0][0], boxes[0][1])
            bottom_right = (
                current_mouse_position[0],
                current_mouse_position[1])
            cv2.rectangle(frame, top_left, bottom_right, (0, 255, 0), 2)

        #####################################################################

        # if we have a selected region

        if (cropped):

            # detect and match features from current image

            keypoints, descriptors = feature_object.detectAndCompute(
                frame if use_lightglue else gray_frame, None)

            # get best matches (and second best matches) between current and
            # cropped region features using a k Nearst Neighboour (kNN)
            # radial matcher with k=2

            matches = []
            good_matches = []
            if ((descriptors is not None) and (len(descriptors) > 1) and
                    (descriptors_cropped_region is not None)):

                if (use_lightglue):

                    # LightGlue uses the position of the features in addition
                    # to the descriptors, and directly gives the good matches

                    matcher.setPairInfo(
                        cv2.KeyPoint_convert(keypoints_cropped_region),
                        cv2.KeyPoint_convert(keypoints),
                        crop.shape[1::-1], frame.shape[1::-1])
                    good_matches = matcher.match(
                        descriptors_cropped_region, descriptors)
                else:
                    matches = matcher.knnMatch(
                        descriptors_cropped_region,
                        trainDescriptors=descriptors, k=2)

            # perform a first match to second match ratio test as original
            # SIFT paper (known as Lowe's ration) using the matching distances
            # of the first and second matches

            try:
                for (m, n) in matches:
                    if m.distance < 0.7 * n.distance:
                        good_matches.append(m)
            except ValueError:
                print("caught error - no matches from current frame")

            # fit an ellipse to the detection

            if (show_ellipse_fit):
                destination_pts = np.float32(
                    [keypoints[m.trainIdx].pt
                        for m in good_matches]).reshape(-1, 1, 2)

                # least squares ellipse fitting requires at least 5 points

                if (len(destination_pts) > 5):
                    ellipseFit = cv2.fitEllipse(destination_pts)
                    cv2.ellipse(frame, ellipseFit, (0, 0, 255), 2, 8)

            # if set to compute homography also

            if (compute_object_position_via_homography):

                # check we have enough good matches

                if len(good_matches) > MIN_MATCH_COUNT:

                    # construct two sets of points - source (the selected
                    # object/region points), destination (the current frame
                    # points)

                    source_pts = np.float32(
                        [keypoints_cropped_region[m.queryIdx].pt
                            for m in good_matches]).reshape(-1, 1, 2)
                    destination_pts = np.float32(
                        [keypoints[m.trainIdx].pt
                            for m in good_matches]).reshape(-1, 1, 2)

                    # compute the homography (matrix transform) from one set to
                    # the other using RANSAC [Fischler / Bolles, 1981] or
                    # MAGSAC++ [Barath et al., 2020]

                    method = cv2.USAC_MAGSAC if use_magsac else cv2.RANSAC
                    H, mask = cv2.findHomography(
                        source_pts, destination_pts, method, 5.0)

                    if (H is None):
                        print("No homography found")

                    elif (transform_image_via_homography):

                        # if we are transforming the whole image

                        h, w, c = frame.shape

                        # create empty image and transform cropped area into it

                        transformOverlay = np.zeros((w, h, 1), np.uint8)
                        transformOverlay = cv2.warpPerspective(
                            crop, H, (w, h), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)

                        # add both together to get output where re-inserted
                        # cropped region is brighter than the surronding area
                        # so we can visualize the warped image insertion

                        frame = cv2.addWeighted(
                            frame, 0.5, transformOverlay, 0.5, 0)

                    else:

                        # extract the bounding co-ordinates of the
                        # cropped/selected region

                        h, w, c = crop.shape
                        boundingbox_points = np.float32(
                            [[0, 0], [0, h - 1], [
                                w - 1, h - 1], [w - 1, 0]]).reshape(-1, 1, 2)

                        # transform the bounding co-ordinates by homography H

                        dst = cv2.perspectiveTransform(boundingbox_points, H)

                        # draw the corresponding

                        frame = cv2.polylines(frame, [np.int32(dst)], True,
                                              (0, 0, 255), 3, cv2.LINE_AA)

                    # report which method is in use and number of inliers

                    if (H is not None):
                        cv2.putText(
                            frame, '%s: %d inliers / %d matches' % (
                                'MAGSAC++' if use_magsac else 'RANSAC',
                                np.count_nonzero(mask), len(good_matches)),
                            (0, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (0, 0, 255))

                else:
                    print(
                        "Not enough matches for found for homography - %d/%d" %
                        (len(good_matches), MIN_MATCH_COUNT))

            # draw the matches

            draw_params = dict(
                matchColor=(
                    0, 255, 0), singlePointColor=(
                    255, 0, 0), flags=0)
            display_matches = cv2.drawMatches(
                crop,
                keypoints_cropped_region,
                frame,
                keypoints,
                good_matches,
                None,
                **draw_params)
            cv2.imshow(window_name2, display_matches)

        # if running in detection only then draw detections
        # with orientation + scale

        if (show_detection_only):
            keypoints, descriptors = feature_object.detectAndCompute(
                frame if use_lightglue else gray_frame, None)
            frame = cv2.drawKeypoints(frame, keypoints, None, (255, 0, 0), 4)

        #####################################################################

        # display live image

        cv2.imshow(window_name, frame)

        # stop the timer and convert to ms. (to see how long processing and
        # display takes)

        stop_t = ((cv2.getTickCount() - start_t) /
                  cv2.getTickFrequency()) * 1000

        # start the event loop - essential

        # cv2.waitKey() is a keyboard binding function (argument is the time in
        # milliseconds). It waits for specified milliseconds for any keyboard
        # event. If you press any key in that time, the program continues.
        # If 0 is passed, it waits indefinitely for a key stroke.
        # (bitwise and with 0xFF to extract least significant byte of
        # multi-byte response)

        # wait 40ms or less depending on processing time taken (i.e. 1000ms /
        # 25 fps = 40 ms)

        key = cv2.waitKey(max(2, 40 - int(math.ceil(stop_t)))) & 0xFF

        # It can also be set to detect specific key strokes by recording which
        # key is pressed

        # e.g. if user presses "x" then exit

        if (key == ord('x')):
            keep_processing = False

        # compute homography position for object

        elif (key == ord('h')):
            compute_object_position_via_homography = not (
                compute_object_position_via_homography)

        # compute transform of whole image via homography

        elif (key == ord('t')):
            transform_image_via_homography = not (
                transform_image_via_homography)

        # compute ellipse fit to matched points

        elif (key == ord('e')):
            show_ellipse_fit = not (show_ellipse_fit)

        # just shown feature points

        elif (key == ord('d')):
            show_detection_only = not (show_detection_only)

        # use SURF points

        elif (key == ord('s')):

            try:
                feature_object = cv2.xfeatures2d.SURF_create(400)
                print("now using - SURF features")
                keypoints_cropped_region = []
                keypoints = []
                matches = []
                cropped = False

                # for SURF also reset the matcher (in case ORB was in use)

                FLANN_INDEX_KDTREE = 1
                index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=1)
                matcher = cv2.FlannBasedMatcher(index_params, search_params)
                use_lightglue = False

            except (AttributeError, cv2.error):
                # needs extra modules + OPENCV_ENABLE_NONFREE at build time
                print("sorry - SURF not available in this OpenCV build\n")

        # use ORB points

        elif (key == ord('o')):

            print("now using - ORB features")
            feature_object = cv2.ORB_create(800)
            keypoints_cropped_region = []
            keypoints = []
            matches = []
            cropped = False

            # for ORB we also need to reset the matcher

            FLANN_INDEX_LSH = 6
            index_params = dict(algorithm=FLANN_INDEX_LSH,
                                table_number=6,  # 12
                                key_size=12,     # 20
                                multi_probe_level=1)  # 2
            matcher = cv2.FlannBasedMatcher(index_params, search_params)
            use_lightglue = False

        # use SIFT points

        elif (key == ord('i')):

            print("now using - SIFT features")
            feature_object = cv2.SIFT_create(400)
            keypoints_cropped_region = []
            keypoints = []
            matches = []
            cropped = False

            FLANN_INDEX_KDTREE = 1
            index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=1)
            matcher = cv2.FlannBasedMatcher(index_params, search_params)
            use_lightglue = False

        # use DISK points + LightGlue matcher (both deep learning based)
        # DISK - [Tyszkiewicz et al., 2020 - https://arxiv.org/abs/2006.13566]
        # LightGlue - [Lindenberger et al., 2023 -
        # https://arxiv.org/abs/2306.13643]

        elif (key == ord('l')):

            try:
                # increase the image size (in multiples of 16) or the maximum
                # number of keypoints for better matching, but slower speed

                disk = cv2.DISK_create("disk.onnx", maxKeypoints=512,
                                       imageSize=(320, 240))
                lightglue = cv2.LightGlueMatcher_create(
                    "disk_lightglue.onnx", scoreThreshold=0.2,
                    type=cv2.LG_DISK)

                print("now using - DISK features + LightGlue matching")
                feature_object = disk
                matcher = lightglue
                keypoints_cropped_region = []
                keypoints = []
                matches = []
                cropped = False
                use_lightglue = True

            except (AttributeError, cv2.error):
                print("sorry - DISK / LightGlue not available")
                print("(needs OpenCV 5.x + files from download-models.sh)\n")

        # toggle homography estimation method

        elif (key == ord('m')):
            use_magsac = not (use_magsac)
            print("now using -", "MAGSAC++" if use_magsac else "RANSAC")

    # close all windows

    cv2.destroyAllWindows()

else:
    print("No video file specified or camera connected.")

#####################################################################
