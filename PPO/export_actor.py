"""Export a trusted local MaskablePPO checkpoint and its own VecNormalize."""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from sb3_contrib import MaskablePPO


class Actor(torch.nn.Module):
    def __init__(self, policy, bias):
        super().__init__()
        self.encoder = policy.mlp_extractor.policy_net
        self.head = policy.action_net
        self.register_buffer("bias", bias)

    def forward(self, obs, action_mask):
        scores = self.head(self.encoder(obs))
        # Rapid Synthesis and Hasty/Daring Touch have zero CP cost.
        # Apply the calibration only when both slots are unavailable.
        restricted = (action_mask[:, 6:7] + action_mask[:, 16:17]) == 0
        scores = scores + restricted.float() * self.bias
        return torch.where(action_mask > 0, scores, -1e8)


def export(source, output, bias_file=None):
    bias = torch.zeros(35)
    if bias_file:
        bias = torch.tensor(json.loads(bias_file.read_text()), dtype=torch.float32)
        assert bias.shape == (35,) and torch.isfinite(bias).all()
    policy = MaskablePPO.load(source / "model.zip", device="cpu").policy.eval()
    with (source / "vecnorm.pkl").open("rb") as f:
        norm = pickle.load(f)
    assert policy.observation_space.shape == (82,) and policy.action_space.n == 35
    assert norm.norm_obs and norm.obs_rms.mean.shape == (82,)
    output.mkdir(parents=True, exist_ok=True)
    stats = dict(mean=norm.obs_rms.mean.tolist(), var=norm.obs_rms.var.tolist(),
                 epsilon=float(norm.epsilon), clip_obs=float(norm.clip_obs))
    model = output / "policy.onnx"
    obs = torch.randn(64, 82, generator=torch.Generator().manual_seed(134))
    mask = (torch.rand(64, 35, generator=torch.Generator().manual_seed(235)) > 0.35).float()
    with torch.no_grad():
        mask[:32, [6, 16]] = 0
        torch.onnx.export(Actor(policy, bias).eval(), (obs[:1], mask[:1]), model,
                          input_names=["obs", "action_mask"], output_names=["logits"],
                          opset_version=17, dynamo=False)
        session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        for x, m in zip(obs.split(1), mask.split(1)):
            scores, = session.run(None, {"obs": x.numpy(), "action_mask": m.numpy()})
            dist = policy.get_distribution(x, action_masks=m.numpy())
            expected = dist.distribution.logits
            if m[0, 6] == 0 and m[0, 16] == 0:
                expected = expected + bias
            np.testing.assert_allclose(torch.tensor(scores).softmax(-1).numpy(),
                                       expected.softmax(-1).numpy(), atol=1e-5)
    (output / "vecnorm.json").write_text(json.dumps(stats), encoding="utf-8")
    print(output, stats["clip_obs"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bias", type=Path)
    args = parser.parse_args()
    export(args.source, args.output, args.bias)
