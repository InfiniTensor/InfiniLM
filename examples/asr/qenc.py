import os

import torch
from asr_device import ASCEND, DEVICE
from encoder_graph import EncoderGraph
from transformers import WhisperFeatureExtractor


class QEncoder(EncoderGraph):
    def __init__(self):
        p = os.path.join(
            os.getenv("ASR_MODEL_ROOT", "/data-aisoft/mechdancer/models"),
            "Qwen3-ASR-1.7B",
        )
        import glob
        import json

        from safetensors.torch import load_file
        from transformers import Qwen3ASRConfig
        from transformers.models.qwen3_asr.modeling_qwen3_asr import (
            Qwen3ASREncoder,
            Qwen3ASRMultiModalProjector,
        )

        c = json.load(open(p + "/config.json"))["thinker_config"]["audio_config"]
        cfg = Qwen3ASRConfig(
            audio_config={
                k: c[k]
                for k in (
                    "encoder_layers",
                    "encoder_attention_heads",
                    "encoder_ffn_dim",
                    "d_model",
                    "output_dim",
                    "n_window",
                    "n_window_infer",
                    "downsample_hidden_size",
                )
            }
        )
        self.tower = Qwen3ASREncoder(cfg.audio_config)
        self.proj = Qwen3ASRMultiModalProjector(cfg)
        d = {
            k.split(".", 2)[2]: v
            for fn in glob.glob(p + "/*.safetensors")
            for k, v in load_file(fn).items()
            if k.startswith("thinker.audio_tower.")
        }
        self.proj.load_state_dict(
            {
                k.replace("proj", "linear_"): d.pop(k)
                for k in list(d)
                if k.startswith("proj")
            }
        )
        self.tower.load_state_dict(d)
        for m in (self.tower, self.proj):
            m.eval().bfloat16().to(DEVICE)
        self.fe = WhisperFeatureExtractor.from_pretrained(p)
        self.qkv = [
            tuple(
                torch.cat(
                    [
                        getattr(p, k)
                        for p in (
                            layer.self_attn.q_proj,
                            layer.self_attn.k_proj,
                            layer.self_attn.v_proj,
                        )
                    ]
                )
                for k in ("weight", "bias")
            )
            for layer in self.tower.layers
        ]

    def fast(self, x, count):
        import torch.nn.functional as F

        t = self.tower
        b = x.size(0)
        x = x.view(b, 128, -1, 100).transpose(1, 2).reshape(-1, 1, 128, 100)
        for conv in (t.conv2d1, t.conv2d2, t.conv2d3):
            x = F.gelu(conv(x))
        x = t.conv_out(x.permute(0, 3, 1, 2).flatten(2))
        x = x + t.positional_embedding.positional_embedding[: x.shape[1]].to(x.dtype)
        x = x.view(b, -1, 1024)[:, :count].contiguous()
        for layer, (w, bias) in zip(t.layers, self.qkv):
            qkv = F.linear(layer.self_attn_layer_norm(x), w, bias).view(
                b, count, 3, 16, 64
            )
            q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
            att = (
                torch.cat(
                    [
                        F.scaled_dot_product_attention(qi, ki, vi)
                        for qi, ki, vi in zip(
                            q.split(104, 2), k.split(104, 2), v.split(104, 2)
                        )
                    ],
                    dim=2,
                )
                .transpose(1, 2)
                .reshape(b, count, 1024)
            )
            x = x + layer.self_attn.out_proj(att)
            x = x + layer.fc2(layer.activation_fn(layer.fc1(layer.final_layer_norm(x))))
        return self.proj(t.ln_post(x))

    def __call__(self, wavs):
        if not getattr(self, "reference", False):
            import numpy as np
            import torch.nn.functional as F

            x = torch.from_numpy(np.stack(wavs)).to(DEVICE)
            length = (x.size(1) + 159) // 160
            if length > 3000:
                raise ValueError("split audio into <=30 second chunks")
            x = F.pad(x, (0, (-x.size(1)) % 16000))
            if not hasattr(self, "filters"):
                self.filters = (
                    torch.from_numpy(self.fe.mel_filters)
                    .float()
                    .T.contiguous()
                    .to(DEVICE)
                )
                self.window = torch.hann_window(
                    400, device="cpu" if ASCEND else DEVICE
                ).to(DEVICE)
            spectrum = torch.stft(x, 400, 160, window=self.window, return_complex=True)[
                ..., :-1
            ]
            mel = (self.filters @ spectrum.abs().square()).clamp_min(1e-10).log10()
            features = (
                torch.maximum(mel, mel.amax((1, 2), keepdim=True) - 8) + 4
            ) * 0.25
            return self.run_encoder(
                self.fast,
                features.bfloat16(),
                length // 100 * 13 + (length % 100 + 7) // 8,
            )
        x = self.fe(
            wavs,
            sampling_rate=16000,
            padding="longest",
            pad_to_multiple_of=16000,
            return_attention_mask=True,
            return_tensors="pt",
        )
        h = self.tower(
            x.input_features.to(DEVICE).bfloat16(), x.attention_mask.to(DEVICE)
        )
        return self.proj(h.last_hidden_state).view(len(wavs), -1, 2048)


if __name__ == "__main__":
    import soundfile as sf

    with torch.inference_mode():
        a, s = sf.read("FireRedASR2S-main/assets/hello_zh.wav", dtype="float32")
        print(QEncoder()([a]).shape)
