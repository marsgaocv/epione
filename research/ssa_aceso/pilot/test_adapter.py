"""Small CPU checks with the same channel dimensions as the pilot."""
import torch
from torch.nn import functional as F
from adapter import SSA, readout, jaccard


def test_gate_and_readout():
    torch.manual_seed(0)
    net = SSA()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
    h = torch.randn(1, 1536, 8*64)
    z = torch.randn(1, 3, 512)
    w = torch.randn(1, 3, 1536, 1) * .01
    b = torch.randn(1, 3)
    logits = F.conv1d(h, w[0], b[0])
    for n in range(2):
        opt.zero_grad(set_to_none=True)
        update, routes = net(h, z)
        assert routes.shape == (3, 8, 4)
        result = readout(logits, w, update)
        explicit = torch.stack([
            F.conv1d(h + u.repeat_interleave(64, 0).T, w[0,i:i+1], b[0,i:i+1])[0,0]
            for i, u in enumerate(update)
        ], dim=1)
        torch.testing.assert_close(result[0], F.softplus(explicit), rtol=1e-5, atol=2e-6)
        if not n:
            torch.testing.assert_close(result, F.softplus(logits).transpose(1,2))
        result.mean().backward()
        for name, param in net.named_parameters():
            assert torch.isfinite(param.grad).all()
            assert bool(param.grad.abs().sum()) == (name == 'alpha' or n == 1)
        opt.step()


def test_overlap():
    top = torch.tensor([[[0,1,2,3]], [[2,3,4,5]]])
    torch.testing.assert_close(jaccard(top), torch.tensor(2/6))
    assert jaccard(top[:1].expand(3,-1,-1)) == 1
