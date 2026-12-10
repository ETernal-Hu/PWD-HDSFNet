"""Inference-time gate interventions used for Tables 3 and 5.

The BFG-Fuse gate tensor is modified without retraining: overriding it with a constant, or with
the mirrored direction. These are diagnostic probes, not new models.
"""
import torch


def _hooks(model):
    return [(n, m) for n, m in model.named_modules() if type(m).__name__ == "BFG_Fuse"]


def set_gates(model, value=None, mirror=False):
    """value: constant gate level in [0, 1]; mirror: swap the two directional halves."""
    handles = []
    for _, blk in _hooks(model):
        def hook(mo, inp, out, value=value, mirror=mirror):
            g = torch.sigmoid(out) if out.shape[1] == 2 else out
            if mirror:
                g = torch.cat([g[:, 1:2], g[:, 0:1]], dim=1)
            if value is not None:
                g = torch.full_like(g, value)
            return g
        handles.append(blk.reliability.register_forward_hook(hook))
    return handles


def clear(handles):
    for h in handles:
        h.remove()
