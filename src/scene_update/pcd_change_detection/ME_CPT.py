# Modified from https://github.com/WHU-USI3DV/ME-CPT

import torch
import torch.nn as nn
import torch.nn.functional as F

import py_utils.utils_torch as utils_torch

from . import point_transformer_v3


class ME_CPT(nn.Module):

    def __init__(
        self,
        in_channels=4,
        num_classes=4,
        backbone_out_channels=64,
    ):

        super().__init__()

        ptv = point_transformer_v3.PointTransformerV3
        self.backbone = ptv(in_channels=in_channels)
        self.seg_head = nn.Linear(backbone_out_channels, num_classes)

    @torch.no_grad()
    def forward_inference_label(self, input_dict):

        device = utils_torch.get_model_device(self)
        _input_dict = {
            "feat": input_dict["feat"].to(device),
            "coord": input_dict["coord"].to(device),
            "grid_coord": input_dict["grid_coord"].to(device),
            "offset": input_dict["offset"].to(device),
        }
        point = self.backbone(_input_dict)
        seg_logits = self.seg_head(point["feat"])
        return seg_logits

    @torch.no_grad()
    def forward_inference(self, input_dict):

        seg_logits = self.forward_inference_label(input_dict)

        original_coord = input_dict["original_coord"]
        outputs = []
        _ind = 0
        for P1, P2 in original_coord:

            N1 = len(P1)
            N2 = len(P2)

            p1 = F.softmax(seg_logits[_ind : _ind + N1, :2], dim=-1)
            p2 = F.softmax(seg_logits[_ind + N1 : _ind + N1 + N2, 2:], dim=-1)
            p1 = p1.cpu().numpy()
            p2 = p2.cpu().numpy()
            _ind = _ind + N1 + N2

            outputs.append((P1, p1, P2, p2))
        return outputs

    def forward_train(self, input_dict):

        device = utils_torch.get_model_device(self)
        _input_dict = {
            "feat": input_dict["feat"].to(device),
            "coord": input_dict["coord"].to(device),
            "grid_coord": input_dict["grid_coord"].to(device),
            "offset": input_dict["offset"].to(device),
        }

        point = self.backbone(_input_dict)
        seg_logits = self.seg_head(point["feat"])
        return seg_logits

    def forward(self, input_dict):

        if self.training:
            return self.forward_train(input_dict)
        return self.forward_inference(input_dict)
