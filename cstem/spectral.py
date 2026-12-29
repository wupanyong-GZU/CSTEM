"""Frequency-domain forecasting from the observed history."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class ComplexSpectralFilter(nn.Module):
    """
    Learnable complex-valued frequency filter.

    Input:
        spectrum: [B, N, F]

    Output:
        filtered spectrum: [B, N, F]
    """

    def __init__(self, freq_bins):
        super().__init__()
        self.real_gain = nn.Parameter(torch.ones(freq_bins))
        self.imag_gain = nn.Parameter(torch.zeros(freq_bins))

    def forward(self, spectrum):
        gain = torch.complex(
            self.real_gain,
            self.imag_gain,
        ).to(
            device=spectrum.device,
            dtype=spectrum.dtype,
        )

        return spectrum * gain.view(1, 1, -1)


class SpectralForecastBranch(nn.Module):
    """
    Independent frequency-domain forecasting branch.

    Mix three parallel filters and a low-rank correction in the Fourier domain.
    Reconstruct the history before projecting to the forecast horizon.

    Output:
        [B, pred_len, N]
    """

    def __init__(
        self,
        seq_len,
        pred_len,
        keep_freq=8,
        rank=4,
        temperature=0.15,
    ):
        super().__init__()

        if seq_len < 2 or pred_len < 1:
            raise ValueError("invalid frequency branch dimensions")
        if keep_freq < 1 or rank < 1:
            raise ValueError("keep_freq and rank must be positive")

        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.keep_freq = int(keep_freq)
        self.rank = int(rank)

        self.freq_bins = self.seq_len // 2 + 1
        self.max_freq = max(1, self.freq_bins - 1)
        self.temperature = float(temperature)

        # Three independent frequency filters.
        self.base_filter = ComplexSpectralFilter(self.freq_bins)
        self.low_filter = ComplexSpectralFilter(self.freq_bins)
        self.high_filter = ComplexSpectralFilter(self.freq_bins)

        # Low-rank spectral correction.
        self.real_down = nn.Linear(
            self.freq_bins,
            self.rank,
            bias=False,
        )
        self.real_up = nn.Linear(
            self.rank,
            self.freq_bins,
            bias=False,
        )
        self.imag_down = nn.Linear(
            self.freq_bins,
            self.rank,
            bias=False,
        )
        self.imag_up = nn.Linear(
            self.rank,
            self.freq_bins,
            bias=False,
        )

        nn.init.xavier_uniform_(self.real_down.weight)
        nn.init.xavier_uniform_(self.imag_down.weight)
        nn.init.xavier_uniform_(self.real_up.weight, gain=0.05)
        nn.init.xavier_uniform_(self.imag_up.weight, gain=0.05)

        # Adaptive low-pass and high-pass cutoff parameters.
        low_init = min(
            0.30,
            max(0.05, (self.freq_bins // 4) / self.max_freq),
        )

        high_init = max(
            0.55,
            (self.freq_bins - min(self.keep_freq, self.max_freq)) / self.max_freq,
        )
        high_init = min(high_init, 0.95)

        self.low_pass_cut_freq_param = nn.Parameter(torch.tensor(self._logit(low_init)))
        self.high_pass_cut_freq_param = nn.Parameter(torch.tensor(self._logit(high_init)))

        # Base branch starts with larger contribution.
        self.branch_logits = nn.Parameter(torch.tensor([1.5, 0.5, -0.5], dtype=torch.float32))

        # Small learnable correction coefficient.
        self.spectral_correction_scale = nn.Parameter(torch.tensor(0.1))

        self.forecast = nn.Linear(
            self.seq_len,
            self.pred_len,
        )

        nn.init.xavier_uniform_(
            self.forecast.weight,
            gain=0.05,
        )
        nn.init.zeros_(self.forecast.bias)

        self.register_buffer(
            "frequency_index",
            torch.arange(
                self.freq_bins,
                dtype=torch.float32,
            ),
            persistent=False,
        )

    @staticmethod
    def _logit(value):
        value = min(max(float(value), 1e-4), 1.0 - 1e-4)
        return math.log(value / (1.0 - value))

    def _make_band_masks(self, device, dtype):
        frequency = self.frequency_index.to(
            device=device,
            dtype=dtype,
        )

        low_cut = torch.sigmoid(self.low_pass_cut_freq_param) * float(self.max_freq)

        high_cut = torch.sigmoid(self.high_pass_cut_freq_param) * float(self.max_freq)

        temperature = max(self.temperature, 1e-4)

        # Smooth masks are differentiable with respect to cutoff frequency.
        low_mask = torch.sigmoid((low_cut - frequency) / temperature)

        high_mask = torch.sigmoid((frequency - high_cut) / temperature)

        return (
            low_mask.view(1, 1, -1),
            high_mask.view(1, 1, -1),
        )

    def _low_rank_correction(self, spectrum):
        real = spectrum.real
        imag = spectrum.imag

        real_delta = self.real_up(F.gelu(self.real_down(real)))

        imag_delta = self.imag_up(F.gelu(self.imag_down(imag)))

        return torch.complex(
            real_delta,
            imag_delta,
        )

    def forward(self, values):
        """
        values: [B, N, seq_len]

        return: [B, pred_len, N]
        """
        if values.ndim != 3:
            raise ValueError("values must be [B, N, seq_len]")

        if values.shape[-1] != self.seq_len:
            raise ValueError(f"expected history length {self.seq_len}, got {values.shape[-1]}")

        original_dtype = values.dtype

        with torch.autocast(
            device_type=values.device.type,
            enabled=False,
        ):
            values = values.float()

            mean = values.mean(
                dim=-1,
                keepdim=True,
            )

            std = values.std(
                dim=-1,
                keepdim=True,
                unbiased=False,
            ).clamp_min(1e-5)

            normalized = (values - mean) / std

            # FFT along the historical time axis.
            spectrum = torch.fft.rfft(
                normalized,
                dim=-1,
                norm="ortho",
            )

            low_mask, high_mask = self._make_band_masks(
                spectrum.device,
                spectrum.real.dtype,
            )

            low_spectrum = spectrum * low_mask
            high_spectrum = spectrum * high_mask

            base_feature = self.base_filter(spectrum)
            low_feature = self.low_filter(low_spectrum)
            high_feature = self.high_filter(high_spectrum)

            branch_weights = torch.softmax(
                self.branch_logits,
                dim=0,
            )

            filtered = (
                branch_weights[0] * base_feature
                + branch_weights[1] * low_feature
                + branch_weights[2] * high_feature
            )

            # Add low-rank adaptive correction.
            correction = self._low_rank_correction(spectrum)

            filtered = filtered + torch.tanh(self.spectral_correction_scale) * correction

            # Use the same normalization as rFFT.
            reconstructed = torch.fft.irfft(
                filtered,
                n=self.seq_len,
                dim=-1,
                norm="ortho",
            )

            reconstructed = reconstructed * std + mean

            # Independent frequency-domain forecast.
            frequency_forecast = self.forecast(reconstructed)

            frequency_forecast = frequency_forecast.transpose(
                1,
                2,
            ).contiguous()

        return frequency_forecast.to(original_dtype)
