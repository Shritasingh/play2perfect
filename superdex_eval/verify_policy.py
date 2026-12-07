"""Check that superdex_eval.policy.SapgLstmPolicy matches rl_games' own network on random observation
sequences (run with the Isaac venv, which has rl_games installed; no simulator is started).

    .venv_isaacsim/bin/python superdex_eval/verify_policy.py pretrained_assembly/tight_insertion/model.pth
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from superdex_eval.policy import SapgLstmPolicy  # noqa: E402


def rl_games_model(sd: dict, obs_dim: int, num_actions: int):
    from rl_games.algos_torch import model_builder

    params = yaml.safe_load((REPO / "isaacsimenvs/cfg/train/PreciseAssemblySAPG.yaml").read_text())["params"]
    builder = model_builder.ModelBuilder()
    model = builder.load({"model": params["model"], "network": params["network"]})
    # Same construction as rl_games/algos_torch/players.py:38-56 for expl_type mixed_expl_learn_param.
    ids = torch.linspace(50.0, 0.0, 6).reshape(-1, 1)
    net = model.build({
        "actions_num": num_actions, "input_shape": (obs_dim,), "num_seqs": 1, "value_size": 1,
        "normalize_value": True, "normalize_input": True, "type": "extra_param",
        "coef_ids": ids[::1, 0], "coef_id_idx": obs_dim,
    })
    missing, unexpected = net.load_state_dict(sd, strict=False)
    assert not unexpected, unexpected
    assert all("critic" in k or "value" in k for k in missing), missing
    return net.eval()


def main() -> int:
    ckpt = sys.argv[1] if len(sys.argv) > 1 else str(REPO / "pretrained_assembly/tight_insertion/model.pth")
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = (ck[0] if 0 in ck else ck)["model"]
    ours = SapgLstmPolicy(sd).eval()
    ref = rl_games_model(sd, ours.obs_dim, ours.num_actions)

    torch.manual_seed(0)
    n, T = 8, 50
    mean, std = sd["running_mean_std.running_mean"], sd["running_mean_std.running_var"].sqrt()
    states = [torch.zeros(1, n, 1024), torch.zeros(1, n, 1024)]
    worst = 0.0
    for t in range(T):
        obs = (mean + std * torch.randn(n, ours.obs_dim) * 1.5).float()
        a = ours(obs)
        with torch.no_grad():
            res = ref({"is_train": False, "prev_actions": None, "rnn_states": states,
                       "obs": torch.cat([obs, torch.full((n, 1), 50.0)], dim=1)})
        states = list(res["rnn_states"])
        worst = max(worst, (a - res["mus"].clamp(-1, 1)).abs().max().item())
    print(f"{Path(ckpt).name}: obs_dim={ours.obs_dim}  max |action diff| over {T} steps x {n} envs = {worst:.2e}")
    return 0 if worst < 1e-4 else 1


if __name__ == "__main__":
    sys.exit(main())
