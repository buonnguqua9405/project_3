"""ctypes bridge to the optional local CPU implementation of the six policies."""
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from baselines import POLICIES

class Arrays(ct.Structure):
    _fields_ = [(k,ct.c_int) for k in 'ndekh'] + [
        (k,ct.c_void_p) for k in 'dc paths delay bw cap proc dem req load'.split()]


def audit(s, traces, library, jobs):
    simulate = ct.CDLL(str(Path(library).resolve())).simulate
    simulate.argtypes = [ct.POINTER(Arrays),ct.c_int,ct.c_void_p,ct.c_int,ct.c_void_p]
    simulate.restype = None
    n,_,k,h = s['path_indices'].shape
    d,e = len(s['dc_nodes']),len(s['bandwidth'])
    tensors = [s['dc_nodes'].int(),s['path_indices'].int(),
               s['path_delay'].masked_fill(~s['path_exists'],torch.inf),
               s['bandwidth'],s['capacity'],s['processing'],s['demands']]
    tensors = [x.contiguous() for x in tensors]
    if not (s['capacity'].shape==(d,3) and s['demands'].size(1)==3
            and s['processing'].shape==(len(s['demands']),d)
            and s['path_delay'].shape==(n,n,k) and s['path_indices'].shape==(n,n,k,h)
            and s['dc_nodes'].min()>=0 and s['dc_nodes'].max()<n
            and tensors[1].min()>=0 and tensors[1].max()<=e
            and all(x.dtype==torch.float32 for x in tensors[2:])):
        raise ValueError('Invalid topology for native kernel')
    def one(t):
        count = t['counts'].int().contiguous()
        valid = torch.arange(5)<t['length'][:,None]
        total = (s['demands'][t['chain']] * valid[...,None]).sum(1)
        score = (total/s['capacity'].sum(0)).sum(-1)*t['holding']
        req = torch.cat([torch.stack([t[key] for key in
                        ('source','dest','length','holding')],1),t['chain']],1).int().contiguous()
        load = torch.stack([t['bandwidth'],t['limit'],score],1).float().contiguous()
        if not (count.min()>=0 and count.sum()==len(req)==len(load) and req.size(1)==9
                and req[:,:2].min()>=0 and req[:,:2].max()<n and req[:,2].min()>=1
                and req[:,2].max()<=5 and req[:,3].min()>=1 and req[:,3].max()<=20
                and req[:,4:].min()>=0 and req[:,4:].max()<len(s['demands'])):
            raise ValueError('Invalid trace for native kernel')
        args = Arrays(n,d,e,k,h,*(x.data_ptr() for x in tensors+[req,load]))
        out = torch.zeros((len(POLICIES)+1,len(req)),dtype=torch.int32)
        for i in range(len(out)):
            simulate(ct.byref(args),i-1,count.data_ptr(),len(count),out[i].data_ptr())
        return out
    with ThreadPoolExecutor(max_workers=jobs) as executor:
        return list(executor.map(one,traces))
