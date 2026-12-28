#####################################################################

# Utility : convert the ONNX models used by squeezenet.py, yolo.py (YOLOX),
# fcn_segmentation.py, faster-rcnn.py and mask-rcnn.py such that they can be
# run on the GPU by OpenCV 5.x

# Why is this needed ? - if any one layer in a model is not supported on the
# GPU then OpenCV 5.x runs all of the model on the CPU (while OpenCV 4.x only
# used the CPU for that one layer). Here we replace each of these layers with
# others that do the same job or, for the R-CNN models, split the model into a
# number of parts so that only the selection of boxes is done on the CPU.

# Author : Toby Breckon, toby.breckon@durham.ac.uk

# Copyright (c) 2026 Toby Breckon, Durham University, UK
# License : LGPL - http://www.gnu.org/licenses/lgpl.html

# N.B. requires the onnx and onnxruntime modules, which can be temporarily
# installed separately to your main version of Python via:
# (the resulting files are already provided in the models/ sub-directory, hence
# this only needs to be re-run in order to re-create them)

# python3 -m venv /tmp/onnx
# /tmp/onnx/bin/pip install onnx onnxruntime
# /tmp/onnx/bin/python models/convert_models_for_gpu.py

# (original ONNX files are read from the main directory of the repository, as
# created by download-models.sh. The files written alongside this script do not
# contain the weights, but instead refer to them in the original ONNX files)

#####################################################################

import os
import numpy as np
import onnx
import onnxruntime
from onnx import helper, numpy_helper, TensorProto
from onnx.external_data_helper import set_external_data

#####################################################################

output_directory = os.path.dirname(os.path.abspath(__file__))
input_directory = os.path.dirname(output_directory)

#####################################################################

# read one of the original ONNX models


def read_model(name):
    return onnx.load(os.path.join(input_directory, name + ".onnx"))

#####################################################################

# write out a model, referring to weights in the original ONNX file by position


def write_model(model, original, name):

    with open(os.path.join(input_directory, original + ".onnx"), 'rb') as f:
        original_bytes = f.read()

    for tensor in model.graph.initializer:
        weights = numpy_helper.to_array(tensor).tobytes()
        position = original_bytes.find(weights)
        if ((len(weights) > 1024) and (position >= 0)):
            tensor.ClearField('float_data')
            tensor.raw_data = weights
            set_external_data(tensor, "../" + original + ".onnx",
                              offset=position, length=len(weights))
            tensor.ClearField('raw_data')

    output_path = os.path.join(output_directory, name + ".onnx")
    with open(output_path, 'wb') as f:
        f.write(model.SerializeToString())
    print(name + ".onnx :", os.path.getsize(output_path) // 1024, "Kb")

#####################################################################

# list all of the inputs to a layer (including from inside any loops)


def get_inputs(node):
    names = set(node.input)
    for attribute in node.attribute:
        if (attribute.HasField('g')):
            g = attribute.g
            inside = {i.name for i in list(g.input) + list(g.initializer)}
            inside |= {o for n in g.node for o in n.output}
            for n in g.node:
                names |= get_inputs(n) - inside
            names |= {o.name for o in g.output} - inside
    return names - {''}

#####################################################################

# remove any layers and weights that are not used for the output of the model


def remove_unused(graph):

    needed = {o.name for o in graph.output}
    for node in reversed(list(graph.node)):
        if (needed.isdisjoint(node.output)):
            graph.node.remove(node)
        else:
            needed |= get_inputs(node)

    for items in (graph.initializer, graph.input):
        for item in list(items):
            if (item.name not in needed):
                items.remove(item)
    del graph.value_info[:]

#####################################################################

# replace one layer in a model with a list of others


def replace_layer(graph, node, new_nodes):
    position = list(graph.node).index(node)
    graph.node.remove(node)
    for i, new_node in enumerate(new_nodes):
        graph.node.insert(position + i, new_node)

#####################################################################

# replace nearest neighbour x2 re-sizing, by repeating each row and column


def replace_nearest_resize(graph, node, shape):
    n, c, h, w = shape
    out = node.output[0]
    for name, values in (("_split", [n, c, h, 1, w, 1]),
                         ("_repeat", [n, c, h, 2, w, 2]),
                         ("_merge", [n, c, h * 2, w * 2])):
        graph.initializer.append(numpy_helper.from_array(
            np.array(values, np.int64), out + name))
    replace_layer(graph, node, [
        helper.make_node("Reshape", [node.input[0], out + "_split"],
                         [out + "_a"], out + "_a"),
        helper.make_node("Expand", [out + "_a", out + "_repeat"],
                         [out + "_b"], out + "_b"),
        helper.make_node("Reshape", [out + "_b", out + "_merge"],
                         [out], out)])

#####################################################################

# replace bilinear re-sizing, as a matrix multiplication in each direction


def replace_bilinear_resize(graph, node, size_in, size_out, align_corners):

    out = node.output[0]
    position = np.arange(size_out)
    if (align_corners):
        position = position * (size_in - 1) / (size_out - 1)
    else:
        position = (position + 0.5) * size_in / size_out - 0.5
    position = np.clip(position, 0, size_in - 1)
    lower = np.floor(position).astype(int)
    upper = np.minimum(lower + 1, size_in - 1)

    # each row has the weights of the (up to) 2 inputs used for that output

    weights = np.zeros((size_out, size_in), np.float32)
    weights[np.arange(size_out), lower] += 1 - (position - lower)
    weights[np.arange(size_out), upper] += position - lower

    graph.initializer.append(numpy_helper.from_array(
        weights[np.newaxis, np.newaxis], out + "_rows"))
    graph.initializer.append(numpy_helper.from_array(
        weights.T[np.newaxis, np.newaxis].copy(), out + "_columns"))
    replace_layer(graph, node, [
        helper.make_node("MatMul", [out + "_rows", node.input[0]],
                         [out + "_a"], out + "_a"),
        helper.make_node("MatMul", [out + "_a", out + "_columns"],
                         [out], out)])

#####################################################################

# replace automatic padding of layers with the equivalent explicit padding


def replace_auto_padding(graph, shapes):

    for node in graph.node:
        attributes = {a.name: a for a in node.attribute}
        if ((attributes.get("auto_pad") is None)
                or (attributes["auto_pad"].s != b"SAME_UPPER")):
            continue
        kernel = attributes["kernel_shape"].ints
        strides = attributes["strides"].ints
        size_in = shapes[node.input[0]][2:]
        size_out = shapes[node.output[0]][2:]
        total = [max((o - 1) * s + k - i, 0) for i, o, s, k in
                 zip(size_in, size_out, strides, kernel)]
        before = [t // 2 for t in total]
        after = [t - b for t, b in zip(total, before)]
        node.attribute.remove(attributes["auto_pad"])
        node.attribute.append(helper.make_attribute("pads", before + after))

#####################################################################

# extracting the features inside each box, re-sized to a fixed size, is also
# done as a matrix multiplication in each direction. Firstly, get the matrices
# of bilinear weights for a set of boxes (as: top, left, bottom, right) ...


def add_crop_weights(graph, boxes, name, size_in, size_out):

    def constant(suffix, values, value_type):
        graph.initializer.append(numpy_helper.from_array(
            np.array(values, value_type), name + suffix))
        return name + suffix

    def layer(operation, inputs, suffix, **settings):
        graph.node.append(helper.make_node(
            operation, inputs, [name + suffix], name + suffix, **settings))
        return name + suffix

    one = constant("_one", 1, np.float32)
    boxes = layer("Reshape", [boxes, constant(
        "_shape", [-1, 1, 4, 1], np.int64)], "_boxes")

    outputs = []
    for direction, start, size in (("_rows", 0, size_in[0]),
                                   ("_columns", 1, size_in[1])):

        # position of each output = start + (end - start) * step

        first, last = [layer("Gather", [boxes, constant(
            direction + str(i), [i], np.int64)], direction + "_edge" + str(i),
            axis=2) for i in (start, start + 2)]
        steps = constant(direction + "_steps", (
            np.arange(size_out) / (size_out - 1)).reshape(1, 1, -1, 1),
            np.float32)
        length = layer("Sub", [last, first], direction + "_length")
        offset = layer("Mul", [length, steps], direction + "_offset")
        position = layer("Add", [first, offset], direction + "_position")
        position = layer("Mul", [position, constant(
            direction + "_scale", size - 1, np.float32)], direction + "_px")

        # weight of each input = 1 - distance from this position (minimum 0)

        distance = layer("Abs", [layer("Sub", [position, constant(
            direction + "_grid", np.arange(size).reshape(1, 1, 1, -1),
            np.float32)], direction + "_d")], direction + "_distance")
        weights = layer("Relu", [layer(
            "Sub", [one, distance], direction + "_w")],
            direction + "_weights")
        if (direction == "_columns"):
            weights = layer("Transpose", [weights], direction + "_weights_t",
                            perm=[0, 1, 3, 2])
        outputs.append(weights)

    return outputs

#####################################################################

# ... and secondly use them to extract the features inside each box


def add_crop(graph, features, weights, output):
    graph.node.insert(0, helper.make_node(
        "MatMul", [weights[0], features], [output + "_a"], output + "_a"))
    graph.node.insert(1, helper.make_node(
        "MatMul", [output + "_a", weights[1]], [output], output))

#####################################################################

# get the values of all layer outputs in a model for a given input


def get_all_values(model, model_input):

    full = onnx.ModelProto()
    full.CopyFrom(model)
    del full.graph.value_info[:]
    known = {o.name for o in full.graph.output}
    for node in full.graph.node:
        for name in node.output:
            if ((name) and (name not in known)):
                full.graph.output.append(onnx.ValueInfoProto(name=name))

    options = onnxruntime.SessionOptions()
    options.graph_optimization_level = (
        onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL)
    options.log_severity_level = 4
    session = onnxruntime.InferenceSession(full.SerializeToString(), options)
    names = [o.name for o in session.get_outputs()]
    values = session.run(None, {session.get_inputs()[0].name: model_input})
    return dict(zip(names, values))

#####################################################################

# rename values in a model (including inside any loops)


def rename_values(graph, new_names):

    for node in graph.node:
        for names in (node.input, node.output):
            for i, name in enumerate(names):
                names[i] = new_names.get(name, name)
        for attribute in node.attribute:
            if (attribute.HasField('g')):
                rename_values(attribute.g, new_names)
    for item in list(graph.input) + list(graph.output):
        item.name = new_names.get(item.name, item.name)

#####################################################################

# find all the values in a model that depend on the given inputs


def find_dependent(graph, inputs):

    # (all array sizes are fixed, except those after a NonZero or Loop layer)

    depends = set(inputs)
    varying_size = set()
    for node in graph.node:
        layer_inputs = get_inputs(node)
        if (not set(inputs).isdisjoint(node.output)):
            continue
        if ((node.op_type in ("NonZero", "Loop"))
                or (not varying_size.isdisjoint(layer_inputs))):
            varying_size |= set(node.output)
        elif (node.op_type == "Shape"):
            continue
        if (not depends.isdisjoint(layer_inputs)):
            depends |= set(node.output)

    return depends

#####################################################################

# extract the part of a model between the given inputs and outputs, with any
# values that do not depend on these inputs (e.g. the set of anchor boxes)
# stored as constants, using their values from two different test images


def extract_part(model, parts, inputs, outputs, test_values):

    part = onnx.ModelProto()
    part.CopyFrom(model)
    graph = part.graph

    depends = find_dependent(graph, inputs)
    depends_on_image = find_dependent(
        model.graph, [name for part in parts for name in part[0]])

    # stop at the inputs, and at anything that does not depend on them

    for node in list(graph.node):
        if ((depends.isdisjoint(node.output))
                or (not set(inputs).isdisjoint(node.output))):
            graph.node.remove(node)

    del graph.input[:]
    del graph.output[:]
    for items, names in ((graph.input, inputs), (graph.output, outputs)):
        for name in names:
            value = test_values[0][name]
            items.append(helper.make_tensor_value_info(
                name, helper.np_dtype_to_tensor_dtype(value.dtype),
                value.shape))
    remove_unused(graph)

    stored = {i.name for i in graph.initializer}
    for name in sorted(set().union(*[get_inputs(n) for n in graph.node])):
        if ((name not in depends) and (name not in stored)):
            value = test_values[0][name]
            assert name not in depends_on_image, name
            assert np.array_equal(value, test_values[1][name]), name
            graph.initializer.append(numpy_helper.from_array(value, name))

    return part

#####################################################################


# SqueezeNet: remove the dropout layer (which is only used in training)

name = "squeezenet1.1-7"
model = read_model(name)
for node in list(model.graph.node):
    if (node.op_type == "Dropout"):
        for other in model.graph.node:
            for i, layer_input in enumerate(other.input):
                if (layer_input == node.output[0]):
                    other.input[i] = node.input[0]
remove_unused(model.graph)
write_model(model, name, name + "_gpu")

# YOLOX: replace the re-sizing layers

name = "object_detection_yolox_2022nov"
model = read_model(name)
shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
          for v in onnx.shape_inference.infer_shapes(model).graph.value_info}
for node in list(model.graph.node):
    if (node.op_type == "Resize"):
        replace_nearest_resize(model.graph, node, shapes[node.input[0]])
remove_unused(model.graph)
write_model(model, name, name + "_gpu")

# FCN: replace the re-sizing of the output, for the image size that is used in
# fcn_segmentation.py, and remove the 2nd output (which is not used)

name = "fcn-resnet50-11"
size = 500
model = read_model(name)
for output in list(model.graph.output):
    if (output.name != "out"):
        model.graph.output.remove(output)
for node in list(model.graph.node):
    if (node.output[0] == "out"):
        replace_bilinear_resize(model.graph, node, int(np.ceil(size / 8)),
                                size, align_corners=False)
for item, shape in ((model.graph.input[0], [1, 3, size, size]),
                    (model.graph.output[0], [1, 21, size, size])):
    for dimension, value in zip(item.type.tensor_type.shape.dim, shape):
        dimension.dim_value = value
remove_unused(model.graph)
write_model(model, name, name + "_gpu")

# Faster R-CNN / Mask R-CNN: split into the following parts (with input image
# sizes as per faster-rcnn.py / mask-rcnn.py)

# part 1 (GPU) : image -> features + a score and position for each anchor box
# part 2 (CPU) : select the best 100 boxes
# part 3 (GPU) : features inside each box -> class scores + better position
# part 4 (CPU) : select the final set of detections
# part 5 (GPU) : features inside each detection -> masks (Mask R-CNN only, for
#                10 detections at a time to use less GPU memory)

image = "Preprocessor/sub:0"
features = ("FirstStageFeatureExtractor/InceptionV2/InceptionV2"
            "/Mixed_4e/concat:0")
detections = ["detection_boxes:0", "detection_scores:0",
              "detection_classes:0", "num_detections:0"]

for name, height, width in (
        ("faster_rcnn_inception_v2_coco_2018_01_28_2026jul", 800, 600),
        ("mask_rcnn_inception_v2_coco_2018_01_28_2026jul", 800, 800)):

    model = read_model(name)
    use_masks = name.startswith("mask")

    random = np.random.default_rng(0)
    test_values = [
        get_all_values(model, random.integers(
            0, limit, (1, height, width, 3), np.uint8)) for limit in (255, 50)]

    # find the names of the values that pass between each of the parts

    layers = {n.name: n for n in model.graph.node}
    selection = "BatchMultiClassNonMaxSuppression/map"
    count = selection + "/TensorArrayStack_4/TensorArrayGatherV3:0"
    scores = "strided_slice_10:0"
    positions = "Reshape_1:0"
    crops = layers["MaxPool2D/MaxPool"].input[0]
    crop_boxes = layers["Reshape_5"].input[0]
    if (use_masks):
        final_scores, final_positions = "Slice_2:0", "Reshape_7:0"
        boxes = layers["ExpandDims_7"].input[0]
        mask_crops = layers["MaxPool2D_1/MaxPool"].input[0]
    else:
        final_scores = "SecondStagePostprocessor/Slice_1:0"
        final_positions = "SecondStagePostprocessor/Reshape:0"
        boxes = layers["SecondStagePostprocessor/ExpandDims"].input[0]

    parts = [([image], [features, scores, positions]),
             ([scores, positions], [boxes, count, crop_boxes]),
             ([crops], [final_scores, final_positions]),
             ([final_scores, final_positions, boxes, count], detections)]
    if (use_masks):
        parts.append(([mask_crops], ["Squeeze_4:0"]))

    shapes = {n: v.shape for n, v in test_values[0].items()
              if isinstance(v, np.ndarray)}
    shapes[image] = (1, 3, height, width)
    feature_size = shapes[features][2:]
    crop_size = shapes[crops][-1]

    for i, (inputs, outputs) in enumerate(parts):

        part = extract_part(model, parts, inputs, outputs, test_values)
        graph = part.graph
        replace_auto_padding(graph, shapes)

        for node in list(graph.node):
            if (node.op_type == "Resize"):
                replace_bilinear_resize(
                    graph, node, shapes[node.input[0]][-1],
                    shapes[node.output[0]][-1], align_corners=True)

        # output matrices to extract the features inside each selected box ...

        if ((i == 1) or ((i == 3) and (use_masks))):
            for weights in add_crop_weights(
                    graph, crop_boxes if (i == 1) else outputs[0], "crop",
                    feature_size, crop_size):
                size = ([feature_size[0]] if "rows" in weights
                        else [feature_size[1]])
                graph.output.append(helper.make_tensor_value_info(
                    weights, TensorProto.FLOAT, [100, 1] + (
                        [crop_size] + size if "rows" in weights
                        else size + [crop_size])))

        # ... and use these in the next part

        if (i in (2, 4)):
            del graph.input[:]
            number = 100 if (i == 2) else 10
            weights = ["crop_rows_weights", "crop_columns_weights_t"]
            for name_in, shape in (
                    (features, shapes[features]),
                    (weights[0], [number, 1, crop_size, feature_size[0]]),
                    (weights[1], [number, 1, feature_size[1], crop_size])):
                graph.input.append(helper.make_tensor_value_info(
                    name_in, TensorProto.FLOAT, shape))
            add_crop(graph, features, weights, inputs[0])
            if (i == 4):
                graph.output[0].type.tensor_type.shape.dim[0].dim_value = 10

        for item in list(graph.output):
            if (item.name == crop_boxes):
                graph.output.remove(item)
        remove_unused(graph)

        # use clearer names for the inputs and outputs (as in the examples)

        rename_values(graph, {
            image: "image", features: "features", scores: "anchor_scores",
            positions: "anchor_positions", boxes: "boxes", count: "box_count",
            "crop_rows_weights": "crop_rows",
            "crop_columns_weights_t": "crop_columns",
            final_scores: "class_scores", final_positions: "class_positions",
            "Squeeze_4:0": "masks", **{d: d[:-2] for d in detections}})

        write_model(part, name, name + "_part" + str(i + 1))

#####################################################################
