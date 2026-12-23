# backend/yolov5_weights.py
"""
Loads the YOLOv5 checkpoint in results/exp5/weights/best.pt with plain PyTorch.

A YOLOv5 .pt file stores the model as Python objects that point to classes in the
YOLOv5 repository (models.common.Conv and so on). The classes below have the same
names and fields, so the file opens without cloning that repository. The file is
read in PyTorch's weights_only mode, which refuses any class not listed here.
"""

from collections import OrderedDict

import torch
from torch import nn


class Conv(nn.Module):
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class Bottleneck(nn.Module):
    def forward(self, x):
        out = self.cv2(self.cv1(x))
        return x + out if self.add else out


class C3(nn.Module):
    def forward(self, x):
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


class SPPF(nn.Module):
    def forward(self, x):
        x = self.cv1(x)
        y1 = self.m(x)
        y2 = self.m(y1)
        return self.cv2(torch.cat((x, y1, y2, self.m(y2)), 1))


class Concat(nn.Module):
    def forward(self, x):
        return torch.cat(x, self.d)


class Detect(nn.Module):
    """Turns the three feature maps into boxes: centre x, centre y, w, h, objectness, classes."""

    def forward(self, features):
        rows = []
        for i, feature in enumerate(features):
            out = self.m[i](feature)
            batch, _, ny, nx = out.shape
            out = out.view(batch, self.na, self.no, ny, nx).permute(0, 1, 3, 4, 2).sigmoid()

            gy, gx = torch.meshgrid(torch.arange(ny), torch.arange(nx), indexing="ij")
            grid = torch.stack((gx, gy), 2).to(out) - 0.5
            stride = float(self.stride[i])
            anchors = (self.anchors[i].to(out) * stride).view(1, self.na, 1, 1, 2)

            xy = (out[..., 0:2] * 2 + grid) * stride
            wh = (out[..., 2:4] * 2) ** 2 * anchors
            rows.append(torch.cat((xy, wh, out[..., 4:]), 4).view(batch, -1, self.no))
        return torch.cat(rows, 1)


class DetectionModel(nn.Module):
    def forward(self, x):
        outputs = []
        for layer in self.model:
            if layer.f != -1:  # takes input from earlier layers, not just the last one
                if isinstance(layer.f, int):
                    x = outputs[layer.f]
                else:
                    x = [x if j == -1 else outputs[j] for j in layer.f]
            x = layer(x)
            outputs.append(x if layer.i in self.save else None)
        return x


_ALLOWED = [
    (Conv, "models.common.Conv"),
    (Bottleneck, "models.common.Bottleneck"),
    (C3, "models.common.C3"),
    (SPPF, "models.common.SPPF"),
    (Concat, "models.common.Concat"),
    (Detect, "models.yolo.Detect"),
    (DetectionModel, "models.yolo.DetectionModel"),
    OrderedDict,
    set,
    nn.BatchNorm2d,
    nn.Conv2d,
    nn.MaxPool2d,
    nn.ModuleList,
    nn.Sequential,
    nn.SiLU,
    nn.Upsample,
]


def load_yolov5(path):
    """Returns (model, class_names)."""
    with torch.serialization.safe_globals(_ALLOWED):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = checkpoint["model"].float().eval()
    names = model.names
    if isinstance(names, (list, tuple)):
        names = dict(enumerate(names))
    return model, names
