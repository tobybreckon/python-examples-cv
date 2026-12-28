#!/usr/bin/env bash

################################################################################

# multi model file downloader - (c) 2021 Toby Breckon, Durham University, UK

################################################################################

# works on Linux (inc. Ubuntu), Windows Subsystem for Linux (WSL) and macOS

# this script needs bash, so switch to it if started using another shell
# (e.g. "sh download-models.sh" on Ubuntu, where sh is not bash)

[ -n "$BASH_VERSION" ] || exec bash "$0" "$@"

################################################################################

# models and associated files for automated download

MODELS=(  https://data.pjreddie.com/files/yolov3.weights
          https://raw.githubusercontent.com/AlexeyAB/darknet/master/cfg/yolov3.cfg
          https://huggingface.co/opencv/opencv_contribution/resolve/main/yolov3/yolov3.onnx
          https://raw.githubusercontent.com/AlexeyAB/darknet/master/data/coco.names
          https://raw.githubusercontent.com/opencv/opencv/master/samples/data/dnn/classification_classes_ILSVRC2012.txt
          https://github.com/onnx/models/raw/main/validated/vision/classification/squeezenet/model/squeezenet1.1-7.onnx
          https://raw.githubusercontent.com/opencv/opencv/master/samples/data/dnn/object_detection_classes_coco.txt
          https://raw.githubusercontent.com/opencv/opencv_extra/master/testdata/dnn/faster_rcnn_inception_v2_coco_2018_01_28.pbtxt
          http://download.tensorflow.org/models/object_detection/faster_rcnn_inception_v2_coco_2018_01_28.tar.gz
          https://github.com/foss-for-synopsys-dwc-arc-processors/synopsys-caffe-models/raw/master/caffe_models/openpose/caffe_model/pose_iter_440000.caffemodel
          https://raw.githubusercontent.com/CMU-Perceptual-Computing-Lab/openpose/master/models/pose/coco/pose_deploy_linevec.prototxt
          https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml
          https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_eye.xml
          https://raw.githubusercontent.com/opencv/opencv/master/data/lbpcascades/lbpcascade_frontalface_improved.xml
          http://download.tensorflow.org/models/object_detection/mask_rcnn_inception_v2_coco_2018_01_28.tar.gz
          https://raw.githubusercontent.com/opencv/opencv_extra/master/testdata/dnn/mask_rcnn_inception_v2_coco_2018_01_28.pbtxt
          http://dl.caffe.berkeleyvision.org/fcn8s-heavy-pascal.caffemodel
          https://raw.githubusercontent.com/opencv/opencv_extra/master/testdata/dnn/fcn8s-heavy-pascal.prototxt
          https://github.com/onnx/models/raw/main/validated/vision/object_detection_segmentation/fcn/model/fcn-resnet50-11.onnx
          https://raw.githubusercontent.com/opencv/opencv/master/samples/data/dnn/object_detection_classes_pascal_voc.txt
          https://raw.githubusercontent.com/PINTO0309/MobileNet-SSD-RealSense/master/caffemodel/MobileNetSSD/MobileNetSSD_deploy.caffemodel
          https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/voc/MobileNetSSD_deploy.prototxt
          https://huggingface.co/opencv/opencv_contribution/resolve/main/faster_rcnn_inception_v2_coco_2018_01_28/faster_rcnn_inception_v2_coco_2018_01_28_2026jul.onnx
          https://huggingface.co/opencv/opencv_contribution/resolve/main/mask_rcnn_inception_v2_coco_2018_01_28/mask_rcnn_inception_v2_coco_2018_01_28_2026jul.onnx
          https://huggingface.co/opencv/opencv_contribution/resolve/main/ssd_mobilenet_v1_coco_2017_11_17/ssd_mobilenet_v1_coco_2017_11_17_2026jul.onnx
          https://github.com/opencv/opencv_zoo/raw/main/models/object_detection_yolox/object_detection_yolox_2022nov.onnx
          https://github.com/fabio-sim/LightGlue-ONNX/releases/download/v0.1.0/disk.onnx
          https://github.com/fabio-sim/LightGlue-ONNX/releases/download/v0.1.0/disk_lightglue.onnx
        )

# associated MD5 checksums (output of md5sum filename)

MD5SUMS=( "4fdfb6d202e9d8e65da14c78b604af95  classification_classes_ILSVRC2012.txt"
          "8fc50561361f8bcf96b0177086e7616c  coco.names"
          "81d7d9cb3438456214afcdb5c83e7bfb  object_detection_classes_coco.txt"
          "c9e6e28e5b84b7b49c436f929b58db91  pose_deploy_linevec.prototxt"
          "5156d31f670511fce9b4e28b403f2939  pose_iter_440000.caffemodel"
          "1f1902262c16c2d9acb9bc4f8a8c266f  faster_rcnn_inception_v2_coco_2018_01_28/frozen_inference_graph.pb"
          "2d6fac0caaec1f9558872755ff34818d  haarcascade_eye.xml"
          "a03f92a797e309e76e6a034ab9e02616  haarcascade_frontalface_default.xml"
          "acee557d79a3684cac72ebd811a4eee0  lbpcascade_frontalface_improved.xml"
          "5708e4e579d8e4eabeec6c555d4234b2  mask_rcnn_inception_v2_coco_2018_01_28.pbtxt"
          "b47e443b313a709e4c39c1caeaa3ecb3  mask_rcnn_inception_v2_coco_2018_01_28/frozen_inference_graph.pb"
          "5ae5d62183cfb6f6d3ac109359d06a1b  object_detection_classes_pascal_voc.txt"
          "8bed6fa43361685f4c78f1c084be7775  MobileNetSSD_deploy.caffemodel"
          "aa2a13fe1fba2c3b7e067067a6749e7e  MobileNetSSD_deploy.prototxt"
          "5d442b0e550e6c640068e7e15e498599  yolov3.cfg"
          "c84e5b99d0e52cd466ae710cadf6d84c  yolov3.weights"
          "c03b2953ebd846c270da1a8e8f200c09  fcn8s-heavy-pascal.caffemodel"
          "532698b83c2e8fa5a010bd996d19d30a  fcn8s-heavy-pascal.prototxt"
          "2ceed3c64cdf0a06823ae78a8b8adcc9  yolov3.onnx"
          "497ad0774f4e0b59e4f2c77ae88fcdfc  squeezenet1.1-7.onnx"
          "23b36ca3a4dd80f9dad6cb19325ce312  fcn-resnet50-11.onnx"
          "ed4e6d60c5a202c7d262535ea4919865  faster_rcnn_inception_v2_coco_2018_01_28_2026jul.onnx"
          "66bdec6ee01af73b9f4c9b74bef036b9  mask_rcnn_inception_v2_coco_2018_01_28_2026jul.onnx"
          "4f1ad21f7602482a91c45c512687d9a9  ssd_mobilenet_v1_coco_2017_11_17_2026jul.onnx"
          "162fa8fdc3979a395018701b60ff02fe  object_detection_yolox_2022nov.onnx"
          "7744024d533b792f2f55a461c20e0f37  disk.onnx"
          "d1dd10434735faebfb9c0314ca9168ab  disk_lightglue.onnx"

        )

################################################################################

DIR_LOCAL_TARGET=/tmp/python-examples-cv-models
PWD_SCRIPT=$(pwd)

################################################################################

# Preset this script to fail on error

set -e

# check for required commands to download and md5 check

for COMMAND in curl tar; do
  if ! command -v $COMMAND > /dev/null; then
    echo "Error: $COMMAND command not found, cannot download."
    exit 1
  fi
done

# (Linux has md5sum, but macOS may only have the md5 command instead)

if command -v md5sum > /dev/null; then
  get_md5() { md5sum < "$1" | cut -d ' ' -f 1; }
elif command -v md5 > /dev/null; then
  get_md5() { md5 -q "$1"; }
else
  echo "Error: md5sum / md5 command not found, cannot verify files."
  exit 1
fi

################################################################################

# Download - perform download of each model

mkdir -p "$DIR_LOCAL_TARGET"
cd "$DIR_LOCAL_TARGET"

for URL in "${MODELS[@]}"; do
  echo
  echo "Downloading ... $URL -> $DIR_LOCAL_TARGET/"
  # (output via the shell, as on some Linux systems the security settings only
  # allow curl itself to write to a limited set of directories)
  curl -L -k "$URL" > "$(basename "$URL")"
done

# un-tar/gz any models that need this

for GZT in *.tar.gz; do
  tar -xzf "$GZT"
  rm "$GZT"
done

################################################################################

# Post Download - check md5sum

echo
echo "Performing MD5 file verification checks ..."

FAILED=0
for ENTRY in "${MD5SUMS[@]}"; do
  MD5=${ENTRY%% *}      # text before the first space
  FILE=${ENTRY##* }     # text after the last space
  if [ -f "$FILE" ] && [ "$(get_md5 "$FILE")" = "$MD5" ]; then
    echo "$FILE: OK"
  else
    echo "$FILE: FAILED"
    FAILED=$((FAILED + 1))
  fi
done

if [ $FAILED -gt 0 ]; then
  echo "Error: $FAILED file(s) missing or did not match, please try again."
  exit 1
fi

# Post Download - link all files to current directory

cd "$PWD_SCRIPT"
echo
echo "Linking files to current directory ..."
ln -sfv "$DIR_LOCAL_TARGET"/* .

################################################################################
