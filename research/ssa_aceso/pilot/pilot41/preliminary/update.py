from pathlib import Path
f=Path('benchmark.py')
s=f.read_text().replace('import tailcheck','import tailcheck, strict')
i=s.index('def verify():')
s=s[:i]+'''def repair(mode,r,k):
    layout.switch(False)
    setmode(mode,True)
    R.candidate=k
    spans=inputs(r)[2]
    with strict.audit(layout,spans,k) as refs:
        forward(r,True)
    changed=strict.reconcile(layout,refs)
    assert changed,('unexplained discrepancy',mode,k)

'''+s[i:]
s=s.replace('            for k in range(len(y)):', '''            for k in range(len(y)):''')
s=s.replace('                for name in full:', '''                if any(not torch.equal(v,local[name][2*k:2*k+2]) for name,v in full.items()):
                    repair(mode,R.rows[i],k)
                    setmode(mode)
                    y=forward(R.rows[i],log=local)
                    setmode(mode,True)
                for name in full:''')
s=s.replace('assert rel<0.003','assert mx==0')
i=s.index('    preds={}')
j=s.index('    return preds',i)
s=s[:i]+'''    preds={}
    targets={'A':R.base['original'][None],'C':Y39[:1],'D':Y39}
    setmode('B')
    targets['B']=np.stack([forward(r,True)[0] for r in R.rows])[None]
    for mode in 'ABCD':
        setmode(mode)
        vals=[]
        for i,r in enumerate(R.rows):
            v=forward(r)
            for k,goal in enumerate(targets[mode][:,i]):
                if not np.array_equal(v[k],goal):
                    print('mismatch',mode,k,i,diff(goal,v[k]))
                    assert mode!='A'
                    repair(mode,r,k)
                    setmode(mode)
                    v=forward(r)
                    np.testing.assert_array_equal(v[k],goal)
            vals.append(v)
            if i%32==31:print('verification',mode,i+1)
        vals=np.stack(vals,axis=1)
        preds[mode]=vals;preds['full'+mode]=targets[mode]
        np.savez('verification.npz',**preds)
        for k,(a,v) in enumerate(zip(targets[mode],vals)):
            np.testing.assert_array_equal(a,v)
            for al in [0,1]:compare(a[:,al],v[:,al],(mode,k,al),.001)
            compare(R.delta(a),R.delta(v),(mode,k,'delta'),.01)
    np.testing.assert_array_equal(preds['C'][0],preds['D'][0])
    with open("layouts.json","w") as f:json.dump(layout.width,f)
''' +s[j:]
f.write_text(s)
