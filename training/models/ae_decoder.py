"""Speech Autoencoder Decoder (training-time, pure).

The shipped `vocoder.onnx` is the same decoder but wrapped with TTL-specific
pre-processing (un-chunking 6× + latent de-normalization via latent_mean/std).
During AE training we operate purely in AE latent space, so those wrappers are
handled externally. This module is the inverse of `AEEncoder`.

Structure (from assets/onnx/tts.json > ae.decoder, verified in
analysis/ARCHITECTURE_MAP.md and analysis/torch_vocoder.py):

    latent [B, 24, T_frames]
      → causal Conv1d 24 → 512  (ksz=7)                        # stem
      → BatchNorm1d(512)                                       # stem_norm (paper A.1.2)
      → 10 × ConvNeXt (ksz=7, dilations [1,2,4,1,2,4,1,1,1,1]) # main stack
      → BatchNorm1d(512)                                       # final_norm
      → causal Conv1d 512 → 2048 (ksz=3)                       # head.layer1
      → PReLU (1 shared channel)
      → Conv1d 2048 → 512 (ksz=1, no bias)                     # head.layer2
      → transpose [0,2,1] + flatten → waveform [B, T_frames * 512]

The `512` in head output is `hop_length`: each frame produces 512 output samples.

Optional head (NOT in the paper, `head="istft"`, see GitHub issue #2):

      → Conv1d 512 → n_fft+2 (ksz=1)  = log-magnitude + phase per STFT bin
      → inverse STFT with overlap-add → waveform [B, T_frames * 512]

Neighbouring frames then overlap (75% for n_fft=2048), instead of being butted
together at every 512-sample boundary. It is not weight-compatible with the
shipped `vocoder.onnx`, so `head="frame"` stays the default.
"""
from __future__ import annotations
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import ConvNeXt1D, causal_pad, symmetric_pad


class ISTFTHead(nn.Module):
    """Vocos-style inverse-STFT output head with exact `T * hop` output length.

    The inverse DFT + windowing + overlap-add is one fixed ConvTranspose1d kernel
    using real arithmetic only, so it exports to ONNX without complex ops.

    Frame t is centred on its own hop (`t*hop + hop/2`), so an output sample
    depends on up to (n_fft - hop) / 2 samples' worth of future frames: 768
    samples (~17 ms) at the defaults. The rest of the decoder stays causal.
    """
    def __init__(self, dim: int, n_fft: int = 2048, hop_length: int = 512):
        super().__init__()
        if n_fft % 2 or (n_fft - hop_length) % 2 or n_fft < 2 * hop_length:
            raise ValueError(f"need even n_fft >= 2*hop, got n_fft={n_fft} hop={hop_length}")
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.trim = (n_fft - hop_length) // 2
        self.proj = nn.Conv1d(dim, n_fft + 2, 1)

        # irfft basis: x[n] = 1/N * sum_k c_k (Re_k cos(2 pi k n / N) - Im_k sin(...)),
        # c_k = 1 for DC / Nyquist and 2 otherwise. k*n is reduced mod N for precision.
        window = torch.hann_window(n_fft, dtype=torch.float64)
        k = torch.arange(n_fft // 2 + 1).unsqueeze(1)
        n = torch.arange(n_fft).unsqueeze(0)
        ang = 2.0 * math.pi * ((k * n) % n_fft).to(torch.float64) / n_fft
        c = torch.full((n_fft // 2 + 1, 1), 2.0, dtype=torch.float64)
        c[0] = c[-1] = 1.0
        basis = torch.cat([c * ang.cos(), -c * ang.sin()], dim=0) * window / n_fft
        # Derived constants: not saved in checkpoints.
        self.register_buffer("basis", basis.unsqueeze(1).float(), persistent=False)
        self.register_buffer("window_sq", window.pow(2).view(1, 1, -1).float(), persistent=False)

    def synthesize(self, real: torch.Tensor, imag: torch.Tensor) -> torch.Tensor:
        """real / imag [B, n_fft//2+1, T] -> wav [B, T * hop]."""
        spec = torch.cat([real, imag], dim=1)
        wav = F.conv_transpose1d(spec, self.basis, stride=self.hop_length)
        env = F.conv_transpose1d(torch.ones_like(spec[:, :1]), self.window_sq, stride=self.hop_length)
        wav = wav[:, 0, self.trim:-self.trim]
        env = env[:, 0, self.trim:-self.trim]
        return wav / env

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x [B, dim, T] -> wav [B, T * hop]."""
        log_mag, phase = self.proj(x).chunk(2, dim=1)
        mag = torch.exp(log_mag).clamp(max=1e2)        # same safeguard as vocos
        return self.synthesize(mag * torch.cos(phase), mag * torch.sin(phase))


class AEDecoder(nn.Module):
    def __init__(
        self,
        ldim: int = 24,
        hdim: int = 512,
        intermediate_dim: int = 2048,
        ksz_init: int = 7,
        ksz: int = 7,
        num_layers: int = 10,
        dilation_lst: tuple[int, ...] = (1, 2, 4, 1, 2, 4, 1, 1, 1, 1),
        head_inter: int = 2048,
        head_out: int = 512,  # = hop_length
        head_ksz: int = 3,
        pad_mode: str = "causal",
        enable_stem_bn: bool = True,
        head: str = "frame",       # "frame" = paper / shipped; "istft" = overlap-add
        istft_n_fft: int = 2048,   # only used by head="istft"
    ):
        super().__init__()
        assert len(dilation_lst) == num_layers
        if head not in ("frame", "istft"):
            raise ValueError(f"head must be 'frame' or 'istft', got {head!r}")
        self.head = head
        self.ksz_init = ksz_init
        self.head_ksz = head_ksz
        self.head_out = head_out  # hop_length (samples per frame)
        self.pad_mode = pad_mode

        self.stem = nn.Conv1d(ldim, hdim, ksz_init, bias=True)
        self.stem_norm = nn.BatchNorm1d(hdim) if enable_stem_bn else nn.Identity()
        self.convnext = nn.ModuleList([
            ConvNeXt1D(hdim, intermediate_dim, ksz, d, pad_mode=pad_mode)
            for d in dilation_lst
        ])
        self.final_norm = nn.BatchNorm1d(hdim)
        if head == "istft":
            self.istft_head = ISTFTHead(hdim, n_fft=istft_n_fft, hop_length=head_out)
        else:
            self.head_layer1 = nn.Conv1d(hdim, head_inter, head_ksz, bias=True)
            self.head_act = nn.PReLU(num_parameters=1)
            self.head_layer2 = nn.Conv1d(head_inter, head_out, 1, bias=False)

    def _pad(self, x, ksz, d=1):
        return causal_pad(x, ksz, d) if self.pad_mode == "causal" else symmetric_pad(x, ksz, d)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z [B, ldim, T_frames] -> wav [B, T_frames * hop_length]."""
        B, _, T = z.shape
        x = self.stem(self._pad(z, self.ksz_init))
        x = self.stem_norm(x)
        for blk in self.convnext:
            x = blk(x)
        x = self.final_norm(x)
        if self.head == "istft":
            return self.istft_head(x)
        x = self.head_layer1(self._pad(x, self.head_ksz))
        x = self.head_act(x)
        x = self.head_layer2(x)                               # [B, head_out, T]
        wav = x.transpose(1, 2).reshape(B, T * self.head_out) # [B, T*hop]
        return wav

    @torch.no_grad()
    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def decoder_arch_from_state(ae_state: dict, cfg: dict | None = None) -> dict:
    """AEDecoder kwargs matching the decoder saved in a `train_ae.py` checkpoint.

    `ae_state` is `ckpt["ae"]`. The head type is read from the weights, so
    checkpoints written before `head` existed resolve to "frame".
    """
    cfg = cfg or {}
    kw = dict(
        pad_mode=cfg.get("decoder_pad_mode", "causal"),
        enable_stem_bn=any(k.startswith("decoder.stem_norm.") for k in ae_state),
        head="frame",
    )
    proj = ae_state.get("decoder.istft_head.proj.weight")
    if proj is not None:
        kw.update(head="istft", istft_n_fft=proj.shape[0] - 2)
    return kw


def load_decoder_from_ae_ckpt(ae_ckpt, device: torch.device | str = "cpu") -> AEDecoder:
    """Build an eval-mode AEDecoder (either head) from a `train_ae.py` checkpoint path."""
    ck = torch.load(str(ae_ckpt), map_location=device, weights_only=False)
    if "ae" not in ck:
        raise KeyError(f"key 'ae' not found in checkpoint {ae_ckpt} (keys: {list(ck.keys())})")
    dec = AEDecoder(**decoder_arch_from_state(ck["ae"], ck.get("cfg"))).to(device)
    dec.load_state_dict({k[len("decoder."):]: v for k, v in ck["ae"].items()
                         if k.startswith("decoder.")})
    return dec.eval()


if __name__ == "__main__":
    dec = AEDecoder()
    print(f"AE decoder params: {dec.num_params():,}")
    z = torch.randn(2, 24, 87)
    wav = dec(z)
    print(f"latent {tuple(z.shape)} -> wav {tuple(wav.shape)}")
    assert wav.shape == (2, 87 * 512), f"expected (2, {87*512}), got {wav.shape}"
    print("OK: shapes verified.")
