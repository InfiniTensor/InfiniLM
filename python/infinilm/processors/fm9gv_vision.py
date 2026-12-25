"""Device-aware FM9GV resampling without checkpoint source modifications."""

import sys

import torch
from torch import nn
from torch.nn import functional as F


def _interpolate_bilinear(tensor, size):
    if tensor.device.type == "npu":
        # F.interpolate's deterministic decomposition uses AICPU Index, which
        # fails on 310P1. Dispatch the native forward-only resize instead.
        return torch.ops.aten.upsample_bilinear2d.default(
            tensor.contiguous(), list(size), False
        )
    return F.interpolate(tensor, size=size, mode="bilinear", align_corners=False)


class FM9GVDeviceResampler(nn.Module):
    """Reuse checkpoint weights while removing hard-coded BF16 operations."""

    def __init__(self, resampler):
        super().__init__()
        self.model = resampler
        self.source = sys.modules[type(resampler).__module__]
        self._regions = {}
        self._positions = {}
        if resampler.query.device.type == "npu":
            # 310P matmul needs owned contiguous projection weights, not offset views.
            for name, weight, bias in zip(
                ("q", "k", "v"),
                resampler.attn.in_proj_weight.chunk(3),
                resampler.attn.in_proj_bias.chunk(3),
            ):
                self.register_buffer(name + "_weight", weight.clone())
                self.register_buffer(name + "_bias", bias.clone())

    def _pool_key_value(self, key, value):
        model = self.model
        height, width = key.shape[1:3]
        cache_key = (height, width, str(key.device))
        if cache_key not in self._regions:
            # Geometry is host control data; cache its device copy per resolution.
            geometry = torch.empty(
                (1, 1, height, width),
                dtype=torch.float32 if key.device.type == "npu" else key.dtype,
                device="cpu",
            )
            regions, _, ratio = self.source.slice_image_feature_fm9g(
                geometry, model.num_queries
            )
            self._regions[cache_key] = (
                regions.to(device=key.device, dtype=torch.float32),
                model.cal_best_pooling_size(ratio),
            )
        regions, output_size = self._regions[cache_key]
        # ROIAlign is linear in channels, so K/V share a single launch.
        features = torch.cat((key, value), dim=-1).permute(0, 3, 1, 2).float()
        if features.device.type == "npu":
            import torch_npu

            pooled = torch_npu.npu_roi_align(
                features, regions, 1.0, output_size[0], output_size[1], 0, 0
            )
        else:
            from torchvision.ops import roi_align

            pooled = roi_align(features, regions, output_size, spatial_scale=1.0)
        pooled = pooled.to(key.dtype).flatten(-2).permute(0, 2, 1)
        return pooled.split(model.kv_dim, dim=-1)

    def forward(self, features, patch_sizes):
        model = self.model
        dtype = model.query.dtype
        key_list, value_list = [], []
        # patch_sizes stays on CPU to avoid per-slice scalar device reads.
        for index, (height, width) in enumerate(patch_sizes.tolist()):
            height, width = int(height), int(width)
            feature = (
                features[index, : height * width]
                .T.reshape(1, model.kv_dim, height, width)
                .float()
            )
            scales = (
                feature,
                _interpolate_bilinear(
                    feature,
                    (height * 4, width * 4),
                ),
            )
            keys, values = [], []
            for scaled, embedding, projector in zip(
                scales,
                (model.feature_1x_embedding, model.feature_4x_embedding),
                (model.features_1x_projector, model.features_4x_projector),
            ):
                projected = projector(scaled.to(dtype).permute(0, 2, 3, 1))
                h, w = projected.shape[1:3]
                if features.device.type == "npu":
                    position_key = (h, w)
                    if position_key not in self._positions:
                        side = int(model.pos_embed.shape[0] ** 0.5)
                        # Deterministic interpolation on NPU requires NCHW strides.
                        position = (
                            model.pos_embed.float()
                            .reshape(1, side, side, -1)
                            .permute(0, 3, 1, 2)
                            .contiguous()
                        )
                        self._positions[position_key] = (
                            _interpolate_bilinear(position, (h, w))
                            .permute(0, 2, 3, 1)
                            .flatten(0, 2)
                            .to(dtype)
                        )
                    pos = self._positions[position_key]
                else:
                    pos = self.source.get_abs_pos(model.pos_embed, (h, w))
                value = model.ln_kv(projected.flatten(1, 2))
                key = value + pos[None].to(dtype) + embedding.to(dtype)
                key, value = self._pool_key_value(
                    key.reshape(1, h, w, model.kv_dim),
                    value.reshape(1, h, w, model.kv_dim),
                )
                keys.append(key)
                values.append(value)
            key_list.append(torch.cat(keys, dim=1))
            value_list.append(torch.cat(values, dim=1))

        batch_size = len(key_list)
        query = model._repeat(model.ln_q(model.query), batch_size)
        query = query + model.pos_embed[None].to(dtype)
        if features.device.type == "npu":
            query = query.reshape(batch_size * model.num_queries, 1, model.kv_dim)
            projected = []
            for name, tensor in zip(
                ("q", "k", "v"), (query, torch.cat(key_list), torch.cat(value_list))
            ):
                projection = F.linear(
                    tensor,
                    getattr(self, name + "_weight"),
                    getattr(self, name + "_bias"),
                )
                projected.append(
                    projection.reshape(
                        tensor.shape[0], tensor.shape[1], model.num_heads, -1
                    )
                    .transpose(1, 2)
                    .contiguous()
                )
            q, k, v = projected
            scores = torch.matmul(q * (q.shape[-1] ** -0.5), k.transpose(-1, -2))
            probabilities = scores.softmax(dim=-1, dtype=torch.float32).to(dtype)
            output = (
                torch.matmul(probabilities, v)
                .transpose(1, 2)
                .reshape(batch_size, model.num_queries, model.kv_dim)
            )
            output = model.attn.out_proj(output)
        else:
            # Preserve CPU BF16 projection layout for exact reference comparison.
            query = model.unfold(
                query,
                spatial_size=(model.grid_size, model.grid_size),
                kernel_size=1,
                stride=1,
            )
            output, _ = model.attn(
                query.transpose(0, 1),
                torch.cat(key_list).transpose(0, 1),
                torch.cat(value_list).transpose(0, 1),
            )
            output = output[0].reshape(batch_size, model.num_queries, -1)
        output = model.ln_proj(output)
        output = model.out_mlp(model.ln_post(output))
        return output @ model.proj
