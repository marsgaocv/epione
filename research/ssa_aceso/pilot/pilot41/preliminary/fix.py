from pathlib import Path
f=Path('benchmark.py')
s=f.read_text().replace('import reference as R','import reference as R\nimport tailcheck\nuse_tiles=True\nuse_packed=True\ncheck_tail=False')
a=s.index('    for j,(a,c)')
b=s.index('def mha(',a)
s=s[:a]+'''    global use_tiles
    refs=[]
    for j,(a,c) in enumerate(R.swaps[1:]):
        sel=ids.scatter(-1,slots[...,a-1:a],other[...,c-9:c-8]).contiguous()
        mask.fill_(1).scatter_(-1,sel,0)
        if use_tiles:
            _tiles[(8,2)](q,k,v,b,sel,gk,gv,gb,mask,alts[j],4096,8,num_warps=4,num_stages=1)
        if check_tail or not use_tiles:
            ref=torch.empty_like(out)
            _att[(8,64)](q,k,v,b,sel,gk,gv,gb,mask,ref,4096,8,num_warps=4,num_stages=1)
            if check_tail:
                R.candidate=j+1
                ref39=R.fused(q,k,v,b,dtype,8,True)
                assert torch.equal(ref39[:,R.lo:R.hi],ref[:,R.lo:R.hi])
                if use_tiles and not torch.equal(ref[:,1984:2112],alts[j:j+1]):
                    print("tile difference",j,(ref[:,1984:2112]-alts[j:j+1]).float().norm().item())
                    use_tiles=False
            refs.append(ref[:,1984:2112])
    if not use_tiles:alts=torch.cat(refs)
    return out,alts[:,R.lo-1984:R.hi-1984]

''' +s[b:]
s=s.replace('x[:,R.lo:R.hi].clone())','x,torch.cat(ys))')
a=s.index('                y,res=extra')
b=s.index('                other=t.repeat',a)
s=s[:a]+'''                global use_packed
                y,res,y0=extra;extra=None
                if use_packed:
                    vals=[] if check_tail else None
                    u=tailcheck.packed(res,y,last,vals)
                if not use_packed or check_tail:
                    ls=[] if check_tail else None
                    def fulls():
                        for alt in y.split(2):
                            z=y0.clone()
                            z[:,R.lo:R.hi].copy_(alt)
                            yield z
                    true=tailcheck.exact(res,fulls(),last,ls)
                    if check_tail and use_packed:
                        for name,v,a in zip(['res','attention','proj','hidden','trunk'],vals,ls):
                            print('tail',name,v.dtype,a.dtype,(v-a).float().norm().item())
                        if not torch.equal(true,u):use_packed=False
                    if not use_packed:u=true
''' +s[b:]
s=s.replace('    R.config=', '    global check_tail\n    R.config=')
s=s.replace('            y=forward(R.rows[i],log=local)','            check_tail=mode=="D"\n            y=forward(R.rows[i],log=local)\n            check_tail=False\n            print("tail flags",use_tiles,use_packed)')
s=s.replace('    print(\'intermediate checks\'', '    print(\'intermediate checks\'')
f.write_text(s)
