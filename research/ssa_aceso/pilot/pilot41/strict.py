import torch
from contextlib import contextmanager

@contextmanager
def audit(layout,spans,k):
    refs={}
    handles=[]
    def capture(name):
        if 'up_blocks.' in name:
            s=64>>int(name.split('up_blocks.')[1].split('.')[0])
            if '.conv_in.' in name:l,h=spans[s*2]
            else:
                l,h=spans[s]
                l-=2;h+=2
        elif 'embedder_128bp' in name or 'project_skip' in name:
            a,z=spans[128]
            l,h=a+6,z-6
        else:l,h=spans[1]
        def store(m,inputs,y):
            refs[name]=(inputs[0][...,l:h].clone(),y[...,l:h].clone(),y.shape[2])
        return store
    for name,(m,f) in layout.ops.items():
        handles.append(m.register_forward_hook(capture(name)))
    try:yield refs
    finally:
        for handle in handles:handle.remove()

@torch.no_grad()
def reconcile(layout,refs):
    changed=[]
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for name,(x,y,N) in refs.items():
            m,f=layout.ops[name]
            r=m.kernel_size[0]//2
            # Locon up consumes outputs from a padded spatial down projection.
            trim=2 if ('.conv_in.' in name or '.conv_out.' in name) else 0
            w=x.shape[-1]
            def test(L):
                z=layout.pack(f,x.contiguous(),L,r)
                return torch.equal(z[...,trim:w-trim],y[...,trim:w-trim])
            if not test(layout.width[name]):
                assert test(N),name
                print('correction',name,layout.width[name],N)
                layout.width[name]=N
                changed.append(name)
    return changed
