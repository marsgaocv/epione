"""One window at a time. No cell-by-bin-by-DNA-channel tensor."""
import torch
from torch import nn
from torch.nn import functional as F


class SSA(nn.Module):
    def __init__(self, film=False):
        super().__init__()
        self.pool = nn.Linear(1536, 1, bias=False)
        self.local = nn.Linear(1536, 64, bias=False)
        self.cell = nn.Linear(512, 64, bias=False)
        self.key = nn.Linear(1536, 64, bias=False)
        self.value = nn.Linear(1536, 64, bias=False)
        self.out = nn.Linear(64, 1536, bias=False)
        self.alpha = nn.Parameter(torch.zeros(()))

        self.gamma = None
        if film:
            self.gamma = nn.Linear(512, 64)
            nn.init.zeros_(self.gamma.weight)
            nn.init.zeros_(self.gamma.bias)

    query_scale = None
    dna_only = False

    def combine(self, d, c, embedding=None):
        if self.gamma is not None and not self.dna_only:
            gamma = self.gamma(embedding)[:, None]
            return self.query_scale * ((1 + gamma) * F.normalize(d, dim=-1, eps=1e-6)
                                       + F.normalize(c, dim=-1, eps=1e-6))
        if self.dna_only:
            # Preserve the same cell-axis layout for attention and the frozen readout.
            q = self.query_scale * F.normalize(d, dim=-1, eps=1e-6)
            return q.expand(c.size(0), -1, -1).contiguous()
        if self.query_scale is None:
            return d + c
        return self.query_scale * (F.normalize(d, dim=-1, eps=1e-6)
                                   + F.normalize(c, dim=-1, eps=1e-6))

    def forward(self, h, z):
        x = h[0].T.float().reshape(-1, 64, 1536)
        q = self.combine(self.local(x.mean(1))[None], self.cell(z[0].float())[:, None], z[0].float())
        q = q.unflatten(-1, (4, 16)) * 0.25
        k, v = [proj(x).unflatten(-1, (4, 16)) for proj in (self.key, self.value)]
        pool = self.pool(x).softmax(1).unsqueeze(-1)
        # Pool projected keys/values with the same weights as one DNA gist.
        scores = torch.einsum('cbhd,ghd->cbhg', q, (pool * k).sum(1))
        gist = torch.einsum('cbhg,ghd->cbhd', scores.softmax(-1), (pool * v).sum(1))
        top = scores.mean(2).topk(4).indices
        raw = torch.einsum('cbhd,cbthd->cbht', q, k[top].flatten(2, 3))
        detail = torch.einsum('cbht,cbthd->cbhd', raw.softmax(-1), v[top].flatten(2, 3))
        return self.alpha * self.out((gist + detail).flatten(2)), top


def readout(logits, weights, update):
    # Linear readout distributes over the skip. Bias is already in logits.
    delta = torch.einsum('cbd,cd->cb', update, weights[0, :, :, 0].float())
    return F.softplus(logits.float() + delta.repeat_interleave(64, 1)[None]).transpose(1, 2)


def jaccard(top):
    # Pairwise intersection sizes from chunk incidence, excluding self-pairs.
    mask = top.new_zeros((*top.shape[:2], 96), dtype=torch.float32).scatter_(2, top, 1)
    inter = torch.einsum('cbg,dbg->bcd', mask, mask)
    n = top.shape[0]
    return ((inter / (8 - inter)).sum((1, 2)) - n).mean() / (n * (n - 1))
