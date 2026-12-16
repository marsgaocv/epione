"""Explicit, resumable LR restart for a completed decoder training budget."""
import torch

def linear_schedule(opt,total,warmup,peaks):
    if not (total>0 and 0<=warmup<total):
        raise ValueError((total,warmup))
    for g,lr in zip(opt.param_groups,peaks):
        g['lr']=lr;g['initial_lr']=lr
    if warmup==0:
        return torch.optim.lr_scheduler.LinearLR(opt,start_factor=1.,end_factor=0.,total_iters=total)
    return torch.optim.lr_scheduler.SequentialLR(opt,[
        torch.optim.lr_scheduler.LinearLR(opt,start_factor=1e-7,total_iters=warmup),
        torch.optim.lr_scheduler.LinearLR(opt,start_factor=1.,end_factor=0.,total_iters=total-warmup)],milestones=[warmup])

def restore(opt,sched,checkpoint,total,warmup,peaks,restart=False):
    opt.load_state_dict(checkpoint['opt'])
    cfg=checkpoint.get('schedule_config')
    if cfg and cfg['origin_step']+cfg['total_steps']==total:
        # Construct the right relative schedule; preserve the optimizer's current LR and all moments.
        lrs=[g['lr'] for g in opt.param_groups]
        sched=linear_schedule(opt,cfg['total_steps'],cfg['warmup'],cfg['peak_lrs'])
        sched.load_state_dict(checkpoint['sched'])
        for g,lr in zip(opt.param_groups,lrs):g['lr']=lr
        return sched,cfg
    if restart:
        remaining=total-int(checkpoint['step'])
        cfg=dict(origin_step=int(checkpoint['step']),total_steps=remaining,warmup=warmup,peak_lrs=peaks)
        return linear_schedule(opt,remaining,warmup,peaks),cfg
    old_total=checkpoint.get('molora',{}).get('max_steps')
    if old_total and old_total!=total:
        raise ValueError('Changing a saved training budget requires --resume-restart-schedule; do not reload a finished zero-LR schedule')
    sched.load_state_dict(checkpoint['sched'])
    cfg=cfg or dict(origin_step=0,total_steps=total,warmup=warmup,peak_lrs=peaks)
    return sched,cfg
