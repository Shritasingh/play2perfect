"""Standalone (rl_games-free) inference for the released SAPG LSTM checkpoints.

Mirrors rl_games' actor path at eval: obs (140) is normalized by the stored
running mean/std (clamped to +-5), the SAPG block-id column is replaced by that
block's learned 32-d embedding, then LSTM(1024) -> LayerNorm -> MLP(ELU)
[1024,1024,512,512] -> mu. Deterministic action = clamp(mu, -1, 1).
Parity with the rl_games player is checked by sim2sim/check_parity.py.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SapgLstmPolicy(nn.Module):
    def __init__(self, ckpt_path: str, block: int = 0, device: str = "cpu"):
        super().__init__()
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ck = ck[0] if 0 in ck else ck
        sd = ck["model"]
        self.obs_mean = sd["running_mean_std.running_mean"].float()
        self.obs_var = sd["running_mean_std.running_var"].float()
        self.embed = sd["a2c_network.extra_params"][block].float()
        n_in = sd["a2c_network.rnn.rnn.weight_ih_l0"].shape[1]
        hid = sd["a2c_network.rnn.rnn.weight_hh_l0"].shape[1]
        self.lstm = nn.LSTM(n_in, hid, 1)
        self.lstm.load_state_dict({k.split("rnn.rnn.")[1]: v for k, v in sd.items() if "rnn.rnn." in k})
        self.ln = nn.LayerNorm(hid)
        self.ln.load_state_dict({"weight": sd["a2c_network.layer_norm.weight"], "bias": sd["a2c_network.layer_norm.bias"]})
        layers, i = [], 0
        while f"a2c_network.actor_mlp.{i}.weight" in sd:
            w = sd[f"a2c_network.actor_mlp.{i}.weight"]
            lin = nn.Linear(w.shape[1], w.shape[0])
            lin.load_state_dict({"weight": w, "bias": sd[f"a2c_network.actor_mlp.{i}.bias"]})
            layers += [lin, nn.ELU()]
            i += 2
        self.mlp = nn.Sequential(*layers)
        w = sd["a2c_network.mu.weight"]
        self.mu = nn.Linear(w.shape[1], w.shape[0])
        self.mu.load_state_dict({"weight": w, "bias": sd["a2c_network.mu.bias"]})
        self.hid = hid
        self.to(device).eval()
        self.device = device
        self.obs_mean, self.obs_var, self.embed = (t.to(device) for t in (self.obs_mean, self.obs_var, self.embed))
        self.state = None

    def reset(self, n: int):
        z = torch.zeros(1, n, self.hid, device=self.device)
        self.state = (z, z.clone())

    def reset_idx(self, idx):
        """Zero the LSTM state of the given batch rows (episode start)."""
        self.state[0][:, idx] = 0.0
        self.state[1][:, idx] = 0.0

    @torch.no_grad()
    def act(self, obs140: torch.Tensor) -> torch.Tensor:
        x = obs140.to(self.device).float().clamp(-10.0, 10.0)
        x = ((x - self.obs_mean) / torch.sqrt(self.obs_var + 1e-5)).clamp(-5.0, 5.0)
        x = torch.cat([x, self.embed.expand(x.shape[0], -1)], dim=1)
        out, self.state = self.lstm(x.unsqueeze(0), self.state)
        out = self.mlp(self.ln(out[0]))
        return self.mu(out).clamp(-1.0, 1.0)
