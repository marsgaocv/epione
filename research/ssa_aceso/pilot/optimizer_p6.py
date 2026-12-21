"""Pilot 6 AdamW groups and read-only measurements of the real training steps."""
import csv
import torch


def adamw(net):
    other = [p for name,p in net.named_parameters() if not name.startswith('gamma.')]
    opt = torch.optim.AdamW([dict(params=other, eps=1e-8),
                             dict(params=list(net.gamma.parameters()), eps=1e-12)], lr=1e-4)
    groups = {p:g for g in opt.param_groups for p in g['params']}
    assert len(groups) == len(list(net.parameters()))
    for name,p in net.named_parameters():
        g = groups[p]
        assert g['eps'] == (1e-12 if name in ('gamma.weight','gamma.bias') else 1e-8)
        assert (g['lr'],g['weight_decay'],g['betas']) == (1e-4,.01,(.9,.999))
    return opt


@torch.no_grad()
def measure(path, net, opt, n, initial, before=None):
    # t=0 captures the first accumulated gradient immediately before update 1.
    groups = {p:g for g in opt.param_groups for p in g['params']}
    def rms(x):
        return x.square().mean().sqrt().item()
    with path.open('a', newline='') as stream:
        writer = csv.writer(stream)
        if not n:
            assert not opt.state
            writer.writerow(['step','tensor','epsilon','gradient_rms','sqrt_vhat_rms',
                             'sqrt_vhat_rms_over_eps','update_rms','displacement_rms','displacement_l2'])
        for name,p in net.named_parameters():
            g = groups[p]
            eps = g['eps']
            disp = p.double() - initial[name].to(device=p.device, dtype=torch.float64)
            v = ratio = None
            update = 0.
            if n:
                state = opt.state[p]
                assert int(state['step']) == n
                root = (state['exp_avg_sq'].double() / (1 - g['betas'][1]**n)).sqrt()
                v = rms(root)
                ratio = v/eps
                update = rms(p.double()-before[name].double())
            writer.writerow([n,name,eps,rms(p.grad.double()),v,ratio,update,rms(disp),disp.norm().item()])
