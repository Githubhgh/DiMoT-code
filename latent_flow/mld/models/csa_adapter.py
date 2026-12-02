"""CSA adapter z = A(E(x)) on each person's latent; stored in CSA latent-flow checkpoints as csa_adapter.*."""
import logging

import torch
import torch.nn as nn

ADAPTER_PREFIX = 'csa_adapter.'


class ResidualMLPAdapter(nn.Module):
    """x + MLP(LayerNorm(x)); the output layer is zero-initialised, so a fresh adapter is the identity."""

    def __init__(self, dim=32, hidden_dim=512, dropout=0.1):
        super().__init__()
        self.norm, self.fc1, self.act = nn.LayerNorm(dim), nn.Linear(dim, hidden_dim), nn.GELU()
        self.dropout, self.fc2 = nn.Dropout(dropout), nn.Linear(hidden_dim, dim)
        nn.init.zeros_(self.fc2.weight); nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        return x + self.fc2(self.dropout(self.act(self.fc1(self.norm(x)))))


def adapter_state_from(path):
    """Adapter weights from an adapter file (state dict) or from a CSA latent-flow checkpoint (``csa_adapter.*`` keys).
    Returns None for a checkpoint without an adapter (e.g. the original latent flow)."""
    sd = torch.load(path, map_location='cpu', weights_only=False)
    if isinstance(sd, dict) and 'state_dict' in sd:
        sd = {k[len(ADAPTER_PREFIX):]: v for k, v in sd['state_dict'].items() if k.startswith(ADAPTER_PREFIX)}
        return sd or None
    return sd


def attach_frozen_adapter(model, path, logger=None):
    """Register a frozen, dropout-free adapter as ``model.csa_adapter`` and route the VAE encoder through it.
    Call after the optimizer parameters are collected or before fit(): the adapter has requires_grad=False either way."""
    sd = adapter_state_from(path)
    if sd is None:
        raise ValueError(f'no CSA adapter weights in {path}')
    a = ResidualMLPAdapter(dropout=0.0); a.load_state_dict(sd)
    for p in a.parameters():
        p.requires_grad_(False)
    model.csa_adapter = a
    enc = model.vae.encode

    def encode(features, mask, return_latent_pre=False):
        out = enc(features, mask, return_latent_pre=return_latent_pre)
        return (model.csa_adapter(out[0]),) + tuple(out[1:])

    model.vae.encode = encode
    (logger or logging.getLogger(__name__)).info(f'CSA adapter attached (frozen) from {path}')
    return a
