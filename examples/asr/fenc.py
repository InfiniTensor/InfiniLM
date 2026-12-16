import json

import kaldi_native_fbank as knf
import numpy as np
import torch
from encoder_graph import EncoderGraph
from safetensors.torch import load_file

from conformer_encoder import ConformerEncoder


class BatchedConformer(ConformerEncoder):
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
        self.tower.eval().cuda().bfloat16()
        self.weights = {
            k[18:]: v.cuda().bfloat16()
            for k, v in d.items()
            if k.startswith("encoder_projector.")
        }

    def gpu_features(self, wavs):
        from torchaudio.compliance.kaldi import get_mel_banks

        if not hasattr(self, "mel"):
            weights, _ = get_mel_banks(80, 512, 16000.0, 20.0, 0.0, 100.0, -500.0, 1.0)
            self.mel = torch.nn.functional.pad(weights, (0, 1)).T.contiguous().cuda()
            self.window = torch.hann_window(400, periodic=False, device="cuda").pow(
                0.85
            )
            self.mu = torch.as_tensor(self.mean, device="cuda", dtype=torch.float32)
            self.scale = torch.as_tensor(self.inv, device="cuda", dtype=torch.float32)
        frames = torch.from_numpy(np.stack(wavs)).cuda().unfold(1, 400, 160) * 32768.0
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
            .cuda()
            .bfloat16()
        )
        return self.run_encoder(self.project, x)

    def project(self, x):
        y, _, _ = self.tower(x, torch.full((len(x),), x.shape[1], device="cuda"))
        y = y[:, : y.shape[1] // 2 * 2].reshape(len(x), -1, 2560)

        def lin(x, name):
            return torch.nn.functional.linear(
                x, self.weights[name + ".weight"], self.weights[name + ".bias"]
            )

        return lin(lin(y, "linear1").relu(), "linear2")
