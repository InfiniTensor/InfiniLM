import json
import os

import kaldi_native_fbank as knf
import numpy as np
import torch
from asr_device import ASCEND, DEVICE
from conformer_encoder import ConformerEncoder
from encoder_graph import EncoderGraph
from safetensors.torch import load_file


class BatchedConformer(ConformerEncoder):
    def forward_equal(self, x):
        # Preprocessor padding only extends the convolution's receptive field.
        # The final output frame starts at 4 * floor((length - 1) / 4).
        from torch.nn import functional as F

        x = F.pad(x, (0, 0, 0, self.input_preprocessor.context - 1))
        conv = self.input_preprocessor
        z = conv.conv(x.unsqueeze(1))
        z = conv.out(z.transpose(1, 2).contiguous().flatten(2))
        pos = self.positional_encoding(z)
        for layer in self.layer_stack:
            z = 0.5 * z + 0.5 * layer.ffn1(z)
            z = layer.mhsa(z, z, z, pos)[0]
            z = conformer_conv(layer.conv, z)
            z = 0.5 * z + 0.5 * layer.ffn2(z)
            z = layer.layer_norm(z)
        return z

    def padding_position_is_0(self, padded_input, input_lengths):
        positions = torch.arange(padded_input.shape[1], device=padded_input.device)
        return (positions < input_lengths[:, None, None]).to(torch.uint8)


class FEncoder(EncoderGraph):
    def __init__(self):
        c = json.load(open("fire/preprocessor_config.json"))
        self.mean = np.array(c["means"])
        self.inv = np.array(c["inverse_std_variences"])
        self.opts = knf.FbankOptions()
        self.opts.frame_opts.dither = 0.0
        self.opts.mel_opts.num_bins = 80
        d = load_file("fire/audio.safetensors")
        self.tower = BatchedConformer(80, 16, 20, 1280)
        self.tower.load_state_dict(
            {k[8:]: v for k, v in d.items() if k.startswith("encoder.")}
        )
        self.tower.eval().to(DEVICE).bfloat16()
        self.mars = os.getenv("ASR_DEVICE") == "mars"
        if self.mars:
            for layer in self.tower.layer_stack:
                layer.mhsa._rel_shift = relative_view
                layer.ffn1.net[2] = torch.nn.SiLU()
                layer.ffn2.net[2] = torch.nn.SiLU()
                layer.conv.swish = torch.nn.SiLU()
        self.weights = {
            k[18:]: v.to(DEVICE).bfloat16()
            for k, v in d.items()
            if k.startswith("encoder_projector.")
        }

    def gpu_features(self, wavs):
        from torchaudio.compliance.kaldi import get_mel_banks

        if not hasattr(self, "mel"):
            weights, _ = get_mel_banks(80, 512, 16000.0, 20.0, 0.0, 100.0, -500.0, 1.0)
            self.mel = (
                torch.nn.functional.pad(weights, (0, 1)).T.contiguous().to(DEVICE)
            )
            self.window = (
                torch.hann_window(
                    400, periodic=False, device="cpu" if ASCEND else DEVICE
                )
                .to(DEVICE)
                .pow(0.85)
            )
            self.mu = torch.as_tensor(self.mean, device=DEVICE, dtype=torch.float32)
            self.scale = torch.as_tensor(self.inv, device=DEVICE, dtype=torch.float32)
        frames = (
            torch.from_numpy(np.stack(wavs)).to(DEVICE).unfold(1, 400, 160) * 32768.0
        )
        frames = frames - frames.mean(-1, keepdim=True)
        emph = frames - 0.97 * torch.cat((frames[:, :, :1], frames[:, :, :-1]), dim=2)
        spec = torch.fft.rfft(emph * self.window, n=512).abs().square()
        fb = (spec @ self.mel).clamp_min(torch.finfo(torch.float32).eps).log()
        return (fb - self.mu) * self.scale

    def features(self, w):
        fb = knf.OnlineFbank(self.opts)
        fb.accept_waveform(16000, (w * 32768).tolist())
        return (
            np.stack([fb.get_frame(i) for i in range(fb.num_frames_ready)]) - self.mean
        ) * self.inv

    def __call__(self, wavs):
        x = (
            self.gpu_features(wavs).bfloat16()
            if not getattr(self, "reference", False)
            else torch.from_numpy(np.stack([self.features(w) for w in wavs]))
            .to(DEVICE)
            .bfloat16()
        )
        return self.run_encoder(self.project, x)

    def project(self, x):
        if self.mars:
            y = self.tower.forward_equal(x)
        else:
            y, _, _ = self.tower(x, torch.full((len(x),), x.shape[1], device=DEVICE))
        y = y[:, : y.shape[1] // 2 * 2].reshape(len(x), -1, 2560)

        def lin(x, name):
            return torch.nn.functional.linear(
                x, self.weights[name + ".weight"], self.weights[name + ".bias"]
            )

        return lin(lin(y, "linear1").relu(), "linear2")


def relative_view(x):
    # In the shifted square, element (i,j) reads column T-1-i+j.
    b, h, t, w = x.shape
    assert w == 2 * t - 1
    a, c, s, d = x.stride()
    return x.as_strided(
        (b, h, t, t), (a, c, s - d, d), x.storage_offset() + (t - 1) * d
    ).contiguous()


def conformer_conv(m, x):
    from torch.nn import functional as F

    y = F.linear(m.pre_layer_norm(x), m.pointwise_conv1.weight.squeeze(2))
    y = F.glu(y, dim=-1)
    y = m.depthwise_conv(y.transpose(1, 2)).transpose(1, 2)
    y = m.swish(m.batch_norm(y))
    return x + F.linear(y, m.pointwise_conv2.weight.squeeze(2))
