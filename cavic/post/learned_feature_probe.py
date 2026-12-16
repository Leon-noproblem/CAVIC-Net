import numpy as np
import torch
from torch import nn

from .learned_probe import joint_residual


class FeatureProbe(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(76, 64)
        self.output = nn.Linear(64, 4)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x):
        return self.output(torch.relu(self.hidden(x)))


def logits_to_joint(x, model):
    # Clipping permits positive gradients where sigmoid cached exact 0/1.
    return joint_residual(x[:, 0].clamp(1e-6, 1 - 1e-6), x[:, 1].clamp(1e-6, 1 - 1e-6), model(x))


def loss_function(q, y):
    ce = -torch.log(q.gather(1, y[:, None]).clamp_min(1e-12)).mean()
    pa, pv = q[:, 1] + q[:, 3], q[:, 2] + q[:, 3]
    ga, gv = ((y == 1) | (y == 3)).float(), ((y == 2) | (y == 3)).float()
    dice_a = (2 * (pa * ga).sum() + 1e-6) / (pa.sum() + ga.sum() + 1e-6)
    dice_v = (2 * (pv * gv).sum() + 1e-6) / (pv.sum() + gv.sum() + 1e-6)
    return ce + 0.5 * (1 - (dice_a + dice_v) / 2)


def assembled(base, decoder, means, ids):
    n = len(ids)
    result = np.zeros((n, 76), np.float32)
    result[:, :12] = base
    result[:, 12:44] = decoder
    valid = ids >= 0
    result[valid, 44:76] = means[ids[valid]]
    return result


def predict(model, base, decoder_chw, means, ids, context, device):
    """Inference accepts only frozen predictions, features and candidate IDs."""
    flat = base.reshape(-1, 12)
    dec = decoder_chw.reshape(32, -1)
    fid = ids.ravel()
    ao, vo = [], []
    model.eval()
    with torch.inference_mode():
        for i in range(0, len(flat), 65536):
            x = torch.from_numpy(
                assembled(flat[i : i + 65536], dec[:, i : i + 65536].T, means, fid[i : i + 65536])
            ).to(device)
            if not context:
                x[:, 9:12] = 0
                x[:, 44:76] = 0
            q = logits_to_joint(x, model)
            ao.append((q[:, 1] + q[:, 3]).cpu().numpy())
            vo.append((q[:, 2] + q[:, 3]).cpu().numpy())
    return np.concatenate(ao).reshape(ids.shape), np.concatenate(vo).reshape(ids.shape)
