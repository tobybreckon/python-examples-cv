#####################################################################

# Utility : convert the OpenPose (COCO) Caffe model to ONNX format for use
# with openpose.py under OpenCV 5.x (which no longer supports Caffe models)

# Author : Toby Breckon, toby.breckon@durham.ac.uk

# Copyright (c) 2026 Toby Breckon, Durham University, UK
# License : LGPL - http://www.gnu.org/licenses/lgpl.html

# N.B. requires OpenCV 4.x (to read the Caffe model) and the onnx module, which
# can be temporarily installed separately to your main version of OpenCV via:
# (the resulting files are already provided in the models/ sub-directory, hence
# this only needs to be re-run in order to re-create them)

# python3 -m venv /tmp/opencv4
# /tmp/opencv4/bin/pip install "opencv-python<5" onnx
# /tmp/opencv4/bin/python models/convert_openpose_to_onnx.py

# (Caffe files are read from the main directory of the repository, as created
# by download-models.sh, and the ONNX files are written alongside this script)

#####################################################################

import os
import re
import cv2
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto
from onnx.external_data_helper import set_external_data

#####################################################################

output_directory = os.path.dirname(os.path.abspath(__file__))
input_directory = os.path.dirname(output_directory)

caffe_config = os.path.join(input_directory, "pose_deploy_linevec.prototxt")
caffe_weights = os.path.join(input_directory, "pose_iter_440000.caffemodel")
onnx_file = "pose_iter_440000.onnx"

max_file_size = 45 * 1024 * 1024   # keep below GitHub file size limits

size = 368   # input size (height and width) used in openpose.py

#####################################################################

# read a (single) named value from the text of a network layer definition


def get_value(layer, key, default=None):
    found = re.search(r'\b' + key + r'\s*:\s*"?([\w.\-]+)"?', layer)
    return found.group(1) if found else default

#####################################################################


# load network weights via OpenCV + network structure from the config. file

net = cv2.dnn.readNetFromCaffe(caffe_config, caffe_weights)

with open(caffe_config, 'rt') as f:
    config = f.read()

# convert each layer in turn (only convolution, ReLU, max pooling and
# concatenation layers are used in this network)

nodes = []
weights = []
latest = {"image": "image"}    # latest output written to each named blob

for layer in re.split(r'\blayers?\s*\{', config)[1:]:

    name = get_value(layer, "name")
    layer_type = get_value(layer, "type").upper()
    inputs = [latest[b] for b in re.findall(r'bottom\s*:\s*"(.+?)"', layer)]
    output = name + "_out"

    pad = int(get_value(layer, "pad", 0))
    stride = int(get_value(layer, "stride", 1))
    kernel = int(get_value(layer, "kernel_size", 1))
    window = dict(kernel_shape=[kernel] * 2, strides=[stride] * 2,
                  pads=[pad] * 4)

    if (layer_type == "CONVOLUTION"):
        w, b = net.getLayer(net.getLayerId(name)).blobs
        weights.append(numpy_helper.from_array(w, name + "_w"))
        weights.append(numpy_helper.from_array(b.flatten(), name + "_b"))
        inputs += [name + "_w", name + "_b"]
        node = helper.make_node("Conv", inputs, [output], name, **window)
    elif (layer_type == "RELU"):
        node = helper.make_node("Relu", inputs, [output], name)
    elif (layer_type == "POOLING"):
        node = helper.make_node("MaxPool", inputs, [output], name,
                                ceil_mode=1, **window)
    elif (layer_type == "CONCAT"):
        node = helper.make_node("Concat", inputs, [output], name, axis=1)
    else:
        raise ValueError("Unsupported layer type: " + layer_type)

    nodes.append(node)
    latest[re.search(r'top\s*:\s*"(.+?)"', layer).group(1)] = output

# write out as an ONNX model

graph = helper.make_graph(
    nodes, "openpose_coco",
    [helper.make_tensor_value_info(
        "image", TensorProto.FLOAT, [1, 3, size, size])],
    [helper.make_tensor_value_info(
        output, TensorProto.FLOAT, [1, 57, size // 8, size // 8])],
    weights)
model = helper.make_model(
    graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
onnx.checker.check_model(model)

# check that both models give the same output for the same (random) input
# (done before splitting the weights, as only OpenCV 5.x can load the result)

net_onnx = cv2.dnn.readNetFromONNX(
    np.frombuffer(model.SerializeToString(), np.uint8))

test_input = np.random.default_rng(0).random((1, 3, size, size), np.float32)
outputs = []
for network in (net, net_onnx):
    network.setInput(test_input)
    outputs.append(network.forward())

# split the weights over a number of smaller files, stored alongside the main
# ONNX file (which refers to each of them by name)

output_path = os.path.join(output_directory, onnx_file)

part = 0
part_size = 0
for tensor in model.graph.initializer:
    if (part_size + len(tensor.raw_data) > max_file_size):
        part += 1
        part_size = 0
    part_size += len(tensor.raw_data)
    set_external_data(tensor, location="%s.data%d" % (onnx_file, part))

# remove any earlier versions, as weights are appended to existing files

for i in range(part + 1):
    if os.path.exists("%s.data%d" % (output_path, i)):
        os.remove("%s.data%d" % (output_path, i))

onnx.save(model, output_path)

# ensure the files are readable by all users

for i in range(part + 1):
    os.chmod("%s.data%d" % (output_path, i), 0o644)

print("Converted to: ", output_path)
print("Maximum difference in output (Caffe - ONNX): ",
      np.max(np.abs(outputs[0] - outputs[1])))

#####################################################################
