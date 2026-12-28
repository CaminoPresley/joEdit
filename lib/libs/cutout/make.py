"""How cutout.onnx.gz was made: the cutout model (BiRefNet lite, MIT) with the same arithmetic in fewer, smaller steps.
The published file spells its deformable convolutions out in thousands of steps that need 9 GB; written as ONNX's own
DeformConv, and without joining big values it only adds up, it needs 1.8 GB and a fifteenth of the time, for the same mask
(within 0.001 of 255). The weights stay in the published model.onnx: cutout.onnx only says where in it they are, so it
goes with exactly that file (picture.rs checks its size). joEdit never runs this script; it is here to make the file again:

  uv run --with onnx==1.24.0 --with onnxruntime==1.32.0 --with numpy make.py <model.onnx> cutout.onnx.gz
"""
import gzip
import math
import sys
import tempfile

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

MODEL, TARGET = sys.argv[1:3]
PARTS = 4  # of the biggest deformable convolutions

source = onnx.load(MODEL)
file = open(MODEL, "rb").read()
original = {t.name: t for t in source.graph.initializer}


def attribute(node, name, default=None):
    return next((helper.get_attribute_value(a) for a in node.attribute if a.name == name), default)


class Graph:
    def __init__(self, nodes):
        self.nodes, self.constants = list(nodes), {}

    def index(self):
        self.maker = {o: n for n in self.nodes for o in n.output}
        self.users = {}
        for n in self.nodes:
            for i in n.input:
                self.users.setdefault(i, []).append(n)

    def prune(self, outputs):
        needed, kept = set(outputs), []
        for n in reversed(self.nodes):
            if any(o in needed for o in n.output):
                kept.append(n)
                needed.update(n.input)
        self.nodes = kept[::-1]
        return needed


count = 0


def fresh(kind):
    global count
    count += 1
    return f"lean/{kind}_{count}"


# ---------- 1. Deformable convolutions: one DeformConv each ----------
g = Graph(source.graph.node)
g.index()
conv_with = {n.input[1]: n for n in g.nodes if n.op_type == "Conv"}
replaced = []
for n in g.nodes:
    if n.op_type == "Conv" and n.input[1].endswith("regular_conv.weight"):
        prefix = n.input[1][: -len("regular_conv.weight")]
        offset, modulator = conv_with[prefix + "offset_conv.weight"], conv_with[prefix + "modulator_conv.weight"]
        sigmoid = g.users[modulator.output[0]][0]
        mask = g.users[sigmoid.output[0]][0]
        assert (sigmoid.op_type, mask.op_type) == ("Sigmoid", "Mul") and len(n.input) == 2
        n = helper.make_node("DeformConv", [offset.input[0], n.input[1], offset.output[0], "", mask.output[0]], list(n.output), name=n.name,
                             kernel_shape=original[n.input[1]].dims[2:], pads=attribute(offset, "pads"))
    replaced.append(n)
g.nodes = replaced
needed = g.prune(["output_image"])

# ---------- 2. Everything that does not depend on the picture, worked out by ONNX Runtime ----------
stage = helper.make_model(helper.make_graph(g.nodes, "cutout", list(source.graph.input), list(source.graph.output),
                                            [t for t in source.graph.initializer if t.name in needed]),
                          opset_imports=[helper.make_opsetid("", 19)], ir_version=9)
folder = tempfile.mkdtemp()
onnx.save(stage, folder + "/stage.onnx")
options = ort.SessionOptions()
options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
options.optimized_model_filepath = folder + "/folded.onnx"
ort.InferenceSession(folder + "/stage.onnx", options, providers=["CPUExecutionProvider"],
                     disabled_optimizers=["ConvBNFusion", "MatMulAddFusion", "TransposeOptimizer", "ConvAddFusion", "ConvMulFusion", "GemmTransposeFusion", "MatMulBNFusion"])
folded = onnx.shape_inference.infer_shapes(onnx.load(folder + "/folded.onnx"))
g = Graph(folded.graph.node)
values = {t.name: numpy_helper.to_array(t) for t in folded.graph.initializer}
shape = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in [*folded.graph.value_info, *folded.graph.input, *folded.graph.output]}


def constant(array):
    """A small table of the new file's own (each one once)."""
    array = np.asarray(array)
    key = (array.dtype.str, array.shape, array.tobytes())
    if key not in constant.known:
        constant.known[key] = fresh("table")
        values[constant.known[key]] = array
    return constant.known[key]


constant.known = {}


def add(nodes, kind, inputs, output=None, **attributes):
    output = output or fresh(kind)
    nodes.append(helper.make_node(kind, inputs, [output], name=output + ":" + kind, **attributes))
    return output


# ---------- 3. The picture cut into tiles: one reshape instead of a thousand splits ----------
g.index()


def tiles_of(name):
    """If this value is the picture cut into n x n tiles stacked as channels, n; else None."""
    n = g.maker.get(name)
    if n is None or n.op_type != "Concat" or attribute(n, "axis") != 0 or len(n.input) != 1:
        return None
    channels = shape[name][1]
    side = round((channels / 3) ** 0.5)
    return side if side * side * 3 == channels else None


nodes = []
for n in g.nodes:
    side = tiles_of(n.output[0])
    if side == 1:
        add(nodes, "Identity", ["input_image"], n.output[0])
    elif side:
        size = 1024 // side
        cut = add(nodes, "Reshape", ["input_image", constant(np.array([3, side, size, side, size], np.int64))])
        turned = add(nodes, "Transpose", [cut], perm=[3, 1, 0, 2, 4])
        add(nodes, "Reshape", [turned, constant(np.array([1, 3 * side * side, size, size], np.int64))], n.output[0])
    else:
        nodes.append(n)
g.nodes = nodes
g.prune(["output_image"])

# ---------- 4. Resizes to the size a value already has ----------
alias = {}
nodes = []
for n in g.nodes:
    n.input[:] = [alias.get(i, i) for i in n.input]
    if n.op_type == "Identity" or (n.op_type == "Resize" and shape[n.output[0]] == shape.get(n.input[0], [1, 3, 1024, 1024] if n.input[0] == "input_image" else None)):
        alias[n.output[0]] = n.input[0]
    else:
        nodes.append(n)
g.nodes = nodes
g.index()

# ---------- 5. A 1x1 convolution of joined values: the sum of one for each, so they are never joined ----------
nodes = []
for n in g.nodes:
    join = g.maker.get(n.input[0]) if n.op_type == "Conv" else None
    if join is None or join.op_type != "Concat" or len(g.users[join.output[0]]) > 1 or list(values[n.input[1]].shape[2:]) != [1, 1]:
        nodes.append(n)
        continue
    sizes = [shape[i][1] for i in join.input]
    weights = [fresh("weights") for _ in sizes]
    nodes.append(helper.make_node("Split", [n.input[1], constant(np.array(sizes, np.int64))], weights, name=fresh("Split"), axis=1))
    total = None
    # The last part first: the bias goes with it.
    for part, weight in zip(join.input, weights):
        maker = g.maker[part]
        bias = [n.input[2]] if total is None and len(n.input) > 2 else []
        if maker.op_type == "Resize":  # it commutes with a 1x1 convolution: enlarge the few channels, not the many
            small = add(nodes, "Conv", [maker.input[0], weight, *bias], kernel_shape=[1, 1])
            if shape[maker.input[0]][2:] == [1, 1]:
                part = small  # one value for the whole picture: adding spreads it
            else:
                part = fresh("Resize")
                nodes.append(helper.make_node("Resize", [small, *maker.input[1:3], constant(np.array([1, 0, *shape[maker.output[0]][2:]], np.int64))], [part], name=part))
                values[nodes[-1].input[3]] = np.array([1, values[n.input[1]].shape[0], *shape[maker.output[0]][2:]], np.int64)
                nodes[-1].attribute.extend(maker.attribute)
        else:
            part = add(nodes, "Conv", [part, weight, *bias], kernel_shape=[1, 1])
        total = part if total is None else add(nodes, "Add", [total, part])
    nodes[-1].output[0] = n.output[0]
g.nodes = nodes
g.prune(["output_image"])
g.index()

# ---------- 6. The full-size branch: 3 -> 64 -> 24 -> 1 channels with nothing between is 3 -> 9 -> 1 ----------
first, second = [next(n for n in g.nodes if n.op_type == "Conv" and n.input[1] == f"decoder.ipt_blk1.{name}.weight") for name in ("conv1", "conv_out")]
last = g.users[second.output[0]][0]
split = g.maker[last.input[1]]
w1, b1 = values[first.input[1]].astype(np.float64), values[first.input[2]].astype(np.float64)
w2, b2 = values[second.input[1]].astype(np.float64), values[second.input[2]].astype(np.float64)
w3 = values[split.input[0]].astype(np.float64)[:, -24:]
assert last.op_type == "Conv" and list(split.output)[-1] == last.input[1] and len(last.input) == 2
into = np.einsum("ok,kchw->ochw", w3[:, :, 0, 0], w2)[0]  # what the last two do to the 64 channels: 64 x 3 x 3
w_new = np.einsum("khw,kcyx->hwcyx", into, w1).reshape(9, 3, 3, 3).astype(np.float32)
b_new = np.einsum("khw,k->hw", into, b1).reshape(9).astype(np.float32)
pick = np.zeros((1, 9, 3, 3), np.float32)
for i in range(9):
    pick[0, i, i // 3, i % 3] = 1
extra = []
small = add(extra, "Conv", [first.input[0], constant(w_new), constant(b_new)], kernel_shape=[3, 3], pads=[1, 1, 1, 1])
add(extra, "Conv", [small, constant(pick), constant((w3[0, :, 0, 0] @ b2).reshape(1).astype(np.float32))], last.output[0], kernel_shape=[3, 3], pads=[1, 1, 1, 1])
g.nodes = [x for n in g.nodes for x in (extra if n is last else [n])]
g.prune(["output_image"])

# ---------- 7. The big deformable convolutions in parts ----------
nodes = []
for n in g.nodes:
    if n.op_type != "DeformConv":
        nodes.append(n)
        continue
    kernel, pad = attribute(n, "kernel_shape"), attribute(n, "pads")
    if math.prod(kernel) < 49 or shape[n.output[0]][2] < 128:
        nodes.append(n)
        continue
    # The answer is a sum over the input's channels: a few channels at a time need a fraction of the memory.
    sizes = constant(np.array([64 // PARTS] * PARTS, np.int64))
    pictures, weights = [fresh("channels") for _ in range(PARTS)], [fresh("weights") for _ in range(PARTS)]
    nodes.append(helper.make_node("Split", [n.input[0], sizes], pictures, name=fresh("Split"), axis=1))
    nodes.append(helper.make_node("Split", [n.input[1], sizes], weights, name=fresh("Split"), axis=1))
    total = None
    for x, w in zip(pictures, weights):
        part = add(nodes, "DeformConv", [x, w, *n.input[2:]], kernel_shape=kernel, pads=pad)
        total = part if total is None else add(nodes, "Add", [total, part])
    nodes[-1].output[0] = n.output[0]
g.nodes = nodes
needed = g.prune(["output_image"])

# ---------- 8. Weights: where they are in the original file; the rest made small ----------
places = {}
for name, tensor in original.items():
    if len(tensor.raw_data) >= 512:
        at = file.find(tensor.raw_data)
        places[(tuple(tensor.dims), tensor.raw_data)] = (tensor, at)
tables = {t.name: numpy_helper.to_array(t) for t in source.graph.initializer if "relative_position_bias_table" in t.name}
window = 7
at = np.stack(np.meshgrid(np.arange(window), np.arange(window), indexing="ij")).reshape(2, -1)
between = (at[:, :, None] - at[:, None, :]).transpose(1, 2, 0) + window - 1
bias_index = (between[..., 0] * (2 * window - 1) + between[..., 1]).astype(np.int64)


def pointer(name, tensor, offset):
    """A weight that stays where it is in the published file."""
    there = onnx.TensorProto(name=name, data_type=tensor.data_type, dims=tensor.dims, data_location=onnx.TensorProto.EXTERNAL)
    for key, value in (("location", "model.onnx"), ("offset", offset), ("length", len(tensor.raw_data))):
        there.external_data.add(key=key, value=str(value))
    return there


initializers, before = [], []
for name in sorted(needed):
    if name not in values:
        continue
    array = values[name]
    tensor = numpy_helper.from_array(array.copy(order="C"), name)
    found = places.get((tuple(tensor.dims), tensor.raw_data))
    if found:
        initializers.append(pointer(name, *found))
        continue
    if array.size > 1000 and array.dtype == np.float32:
        squeezed = array.reshape(array.shape[-3:]) if array.ndim == 4 and array.shape[0] == 1 else array
        table = next((t for t, v in tables.items() if squeezed.ndim == 3 and squeezed.shape == (v.shape[1], 49, 49) and np.array_equal(v[bias_index].transpose(2, 0, 1), squeezed)), None)
        if table:
            gathered = add(before, "Gather", [table, constant(bias_index)], axis=0)
            turned = add(before, "Transpose", [gathered], perm=[2, 0, 1])
            add(before, "Reshape", [turned, constant(np.array(array.shape, np.int64))], name)
            if not any(i.name == table for i in initializers):
                initializers.append(pointer(table, *places[(tuple(original[table].dims), original[table].raw_data)]))
            continue
        if set(np.unique(array)) <= {0.0, -100.0}:
            # The attention mask of shifted windows: -100 between places that are not neighbours in the picture.
            flat = array.reshape(-1, 49, 49)
            ids = np.zeros(flat.shape[:2], np.int32)
            for w in range(len(flat)):
                _, ids[w] = np.unique(flat[w], axis=0, return_inverse=True)
            assert np.array_equal(np.where(ids[:, None, :] != ids[:, :, None], -100, 0), flat)
            rows, columns = constant(ids.reshape(array.shape[:-2] + (1, 49))), constant(ids.reshape(array.shape[:-2] + (49, 1)))
            same = add(before, "Equal", [rows, columns])
            add(before, "Where", [same, constant(np.float32(0)), constant(np.float32(-100))], name)
            continue
    initializers.append(tensor)
used = {i for n in before for i in n.input}
have = {i.name for i in initializers}
initializers += [numpy_helper.from_array(np.asarray(values[n]), n) for n in sorted(used) if n in values and n not in have and n not in tables]

# Short names: they are only for people, and they are most of the file.
names = {"input_image": "input_image", "output_image": "output_image", "": ""}
short = lambda name: names.setdefault(name, f"v{len(names)}")
for n in [*before, *g.nodes]:
    n.input[:], n.output[:] = [short(i) for i in n.input], [short(o) for o in n.output]
    n.name = ""
for i in initializers:
    i.name = short(i.name)
model = helper.make_model(helper.make_graph([*before, *g.nodes], "cutout", list(source.graph.input), list(source.graph.output), initializers),
                          opset_imports=[helper.make_opsetid("", 19)], ir_version=9, producer_name="joedit")
packed = gzip.compress(model.SerializeToString(deterministic=True), 9, mtime=0)
with open(TARGET, "wb") as out:
    out.write(packed)
print(len(source.graph.node), "steps became", len(model.graph.node), "in", len(packed), "bytes")
