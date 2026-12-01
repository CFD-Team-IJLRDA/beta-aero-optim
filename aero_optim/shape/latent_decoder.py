"""
Blade shapes from a low-dimensional latent code z (decoder of a VAE trained on BladeGen blades), in plain numpy.

The decoder is an MLP z -> h -> ... -> K standardised POD coefficients a (SiLU between layers, none after the last); the
blade is profile = base + reshape(((a * scale) @ basis) * s + mu), i.e. a smooth combination of K POD modes of the
training blades, on the baseline's points. The arrays are exported from the trained torch model to an .npz file:
  base (N, 2), mu (2N,), s (), basis (K, 2N), scale (K,), W0, b0, W1, b1, ... (layer weights, W_i of shape (out, in)),
  codes (n, d): latent means of the training blades (the design box and the "inside the training cloud" check),
  pool_codes (m, d), pool_names (m,): latent means of held-out BladeGen blades (initial populations).
A TorchScript decoder (.pt: z (B, d) -> profiles (B, N, 2) [m], e.g. the CST-VAE of vae_study) is also accepted; its
codes, pool_codes and base then come from the companion .npz given as `codes` (torch is imported only in that case).
"""
import numpy as np


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1. + np.exp(-x))


class LatentDecoder:
    def __init__(self, path: str, codes: str | None = None):
        self.torch_module = None
        if path.endswith(".pt"):
            import torch
            torch.set_num_threads(1)
            self.torch_module = torch.jit.load(path, map_location="cpu").eval()
            f = np.load(codes)
            self.base, self.codes = f["base"], f["codes"]
            self.pool_codes = f["pool_codes"] if "pool_codes" in f.files else None
            self.n_dim = self.codes.shape[1]
            self.bounds = np.stack([self.codes.min(0), self.codes.max(0)], 1)
            return
        f = np.load(path)
        self.base, self.mu, self.s = f["base"], f["mu"], float(f["s"])
        self.basis, self.scale = f["basis"], f["scale"]
        n = len([k for k in f.files if k.startswith("W")])
        self.layers = [(f[f"W{i}"], f[f"b{i}"]) for i in range(n)]
        self.codes = f["codes"]
        self.pool_codes = f["pool_codes"] if "pool_codes" in f.files else None
        self.n_dim = self.codes.shape[1]
        self.bounds = np.stack([self.codes.min(0), self.codes.max(0)], 1)

    def reconstruct(self, z: np.ndarray) -> np.ndarray:
        """**Returns** the blade profile (N, 2) [m] of the latent code z (d,)."""
        if self.torch_module is not None:
            import torch
            with torch.no_grad():
                return self.torch_module(torch.tensor(np.asarray(z, float)[None], dtype=torch.float32))[0].double().numpy()
        h = np.asarray(z, dtype=float)
        for i, (W, b) in enumerate(self.layers):
            h = W @ h + b
            if i < len(self.layers) - 1:
                h = _silu(h)
        x = ((h * self.scale) @ self.basis) * self.s + self.mu
        return self.base + x.reshape(-1, 2)


def turn_max(profile: np.ndarray) -> float:
    """**Returns** the largest turn [deg] between consecutive segments of the closed outline (a fold turns ~180 deg)."""
    s = np.roll(profile, -1, 0) - profile
    a = np.arctan2(s[:, 1], s[:, 0])
    return float(np.degrees(np.abs((a - np.roll(a, 1) + np.pi) % (2 * np.pi) - np.pi)).max())
