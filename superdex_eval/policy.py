"""Standalone inference for the Play2Perfect rl_games SAPG LSTM checkpoints (no rl_games / Isaac needed).

Reproduces the deterministic actor forward pass of rl_games' ``actor_critic`` network as configured in
isaacsimenvs/cfg/train/PreciseAssemblySAPG.yaml (network.rnn: lstm 1024, before_mlp, layer_norm;
mlp [1024, 1024, 512, 512] elu; mu_activation None) with SAPG's ``extra_param`` input:

    obs (D) -> RunningMeanStd normalise, clamp +-5           (rl_games running_mean_std.py:92-93)
            -> append extra_params[leader] (32)               (network_builder.py:319-321; deployment/rl_player.py
                                                               appends block id 50.0 = leader = index 0)
            -> LSTM(1024) -> LayerNorm -> MLP(elu) -> mu      (network_builder.py:388-447)
            -> clamp to [-1, 1]                               (clip_actions: 1.0)

Works for the released checkpoints (D = 140) and for the explicit-history variant (D = 776); D is read from
the checkpoint. Use ``check_against_rl_games`` in verify_policy.py to confirm bit-level agreement.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

LEADER = 0  # SAPG block whose policy is evaluated (block id 50.0 -> extra_params row 0)


class SapgLstmPolicy(nn.Module):
    def __init__(self, sd: dict[str, torch.Tensor]):
        super().__init__()
        self.register_buffer("obs_mean", sd["running_mean_std.running_mean"].float())
        self.register_buffer("obs_var", sd["running_mean_std.running_var"].float())
        self.register_buffer("extra", sd["a2c_network.extra_params"][LEADER].float())
        self.obs_dim = self.obs_mean.numel()
        w_ih = sd["a2c_network.rnn.rnn.weight_ih_l0"]
        hidden = sd["a2c_network.rnn.rnn.weight_hh_l0"].shape[1]
        assert w_ih.shape[1] == self.obs_dim + self.extra.numel(), (w_ih.shape, self.obs_dim)
        self.lstm = nn.LSTM(w_ih.shape[1], hidden, num_layers=1)
        self.lstm.load_state_dict({k.split("rnn.rnn.")[1]: v for k, v in sd.items() if "rnn.rnn." in k})
        self.ln = nn.LayerNorm(hidden)
        self.ln.load_state_dict({"weight": sd["a2c_network.layer_norm.weight"], "bias": sd["a2c_network.layer_norm.bias"]})
        layers, i = [], 0
        while f"a2c_network.actor_mlp.{i}.weight" in sd:
            lin = nn.Linear(*sd[f"a2c_network.actor_mlp.{i}.weight"].shape[::-1])
            lin.load_state_dict({"weight": sd[f"a2c_network.actor_mlp.{i}.weight"],
                                 "bias": sd[f"a2c_network.actor_mlp.{i}.bias"]})
            layers += [lin, nn.ELU()]
            i += 2
        self.mlp = nn.Sequential(*layers)
        self.mu = nn.Linear(*sd["a2c_network.mu.weight"].shape[::-1])
        self.mu.load_state_dict({"weight": sd["a2c_network.mu.weight"], "bias": sd["a2c_network.mu.bias"]})
        self.num_actions = self.mu.out_features
        self.state: tuple[torch.Tensor, torch.Tensor] | None = None

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "SapgLstmPolicy":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        ck = ck[0] if 0 in ck else ck
        return cls(ck["model"]).to(device).eval()

    def reset(self, mask: torch.Tensor | None = None) -> None:
        """Zero the LSTM state for all envs, or for envs where mask is True (rl_games zeroes on done)."""
        if self.state is None or mask is None:
            self.state = None
            return
        h, c = self.state
        keep = (~mask.to(h.device)).float().view(1, -1, 1)
        self.state = (h * keep, c * keep)

    @torch.no_grad()
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """obs: (N, obs_dim) float. Returns deterministic actions (N, num_actions) in [-1, 1]."""
        n = obs.shape[0]
        x = ((obs.float() - self.obs_mean) / torch.sqrt(self.obs_var + 1e-5)).clamp(-5.0, 5.0)
        x = torch.cat([x, self.extra.expand(n, -1)], dim=1)
        if self.state is None:
            z = torch.zeros(1, n, self.lstm.hidden_size, device=obs.device)
            self.state = (z, z.clone())
        out, self.state = self.lstm(x.unsqueeze(0), self.state)
        out = self.mlp(self.ln(out.squeeze(0)))
        return self.mu(out).clamp(-1.0, 1.0)
