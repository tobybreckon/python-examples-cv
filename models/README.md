### OpenPose model in ONNX format (for OpenCV 5.x)

- ```pose_iter_440000.onnx``` (+ ```.data0``` to ```.data4```, containing the weights) - the [OpenPose](https://github.com/CMU-Perceptual-Computing-Lab/openpose) body pose model (COCO), as used by ```openpose.py```.

Converted from the original Caffe format model, without any change to the weights, using ```convert_openpose_to_onnx.py```. All of the files must be kept together in the same directory.

This model originates from the OpenPose project and is subject to the [OpenPose license](https://github.com/CMU-Perceptual-Computing-Lab/openpose/blob/master/LICENSE) (academic or non-profit, non-commercial research use only), and not the license of this repository.
