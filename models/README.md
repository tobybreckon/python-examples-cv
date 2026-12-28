### OpenPose model in ONNX format (for OpenCV 5.x)

- ```pose_iter_440000.onnx``` (+ ```.data0``` to ```.data4```, containing the weights) - the [OpenPose](https://github.com/CMU-Perceptual-Computing-Lab/openpose) body pose model (COCO), as used by ```openpose.py```.

Converted from the original Caffe format model, without any change to the weights, using ```convert_openpose_to_onnx.py```. All of the files must be kept together in the same directory.

This model originates from the OpenPose project and is subject to the [OpenPose license](https://github.com/CMU-Perceptual-Computing-Lab/openpose/blob/master/LICENSE) (academic or non-profit, non-commercial research use only), and not the license of this repository.


### Models for use on the GPU (with OpenCV 5.x)

- ```squeezenet1.1-7_gpu.onnx``` - as used by ```squeezenet.py```
- ```object_detection_yolox_2022nov_gpu.onnx``` - as used by ```yolo.py --model yolox```
- ```fcn-resnet50-11_gpu.onnx``` - as used by ```fcn_segmentation.py```
- ```faster_rcnn_inception_v2_coco_2018_01_28_2026jul_part1.onnx``` to ```_part4.onnx``` - as used by ```faster-rcnn.py```
- ```mask_rcnn_inception_v2_coco_2018_01_28_2026jul_part1.onnx``` to ```_part5.onnx``` - as used by ```mask-rcnn.py```

If any one layer in a model is not supported on the GPU, then OpenCV 5.x runs all of that model on the CPU (while OpenCV 4.x only used the CPU for that one layer). These are versions of the original models where such layers have been replaced by others that do the same job or, for the R-CNN models, where the selection of boxes has been split out into separate parts for the CPU (```_part2``` and ```_part4```).

They were created using ```convert_models_for_gpu.py``` and do not contain the main weights. Instead, they read these from the original ONNX files (in the directory above this one), which must first be downloaded using ```download-models.sh``` and must not be changed. The original models remain subject to their own licenses.
