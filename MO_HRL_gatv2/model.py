"""E1, H1 and L1. All topology-dependent tensors belong to Features, not weights."""
import torch
from torch import nn
import torch.nn.functional as F
from features import rows


def projection(n):
    return nn.Sequential(nn.Linear(n,128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128,64))


def head(n):
    return nn.Sequential(nn.Linear(n,64), nn.GELU(), nn.Linear(64,1))


def pool(x, mask):
    m = mask.unsqueeze(-1)
    mean = x.masked_fill(~m,0.).sum(1) / m.sum(1).clamp_min(1)
    maximum = x.masked_fill(~m,-torch.inf).amax(1).masked_fill(~mask.any(1)[:,None],0.)
    return mean, maximum


def dueling(value, advantage, mask):
    mean = advantage.masked_fill(~mask,0.).sum(1,keepdim=True) / mask.sum(1,keepdim=True).clamp_min(1)
    return (value + advantage - mean).masked_fill(~mask,-torch.inf)


class EdgeAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.virtual_edge = nn.Parameter(torch.randn(2,32)*.02)
        self.src = nn.Linear(64,64)
        self.dst = nn.Linear(64,64)
        self.edge = nn.Linear(32,64)
        self.att = nn.Parameter(torch.empty(4,16))
        nn.init.xavier_uniform_(self.att)
        self.message = nn.Linear(96,64)
        self.update_edge = nn.Sequential(nn.Linear(160,64),nn.GELU(),nn.Linear(64,32))
        self.norm_node = nn.LayerNorm(64)
        self.norm_edge = nn.LayerNorm(32)

    def forward(self, h, edge, edges):
        batch, count, _ = h.shape
        n = count-1
        u, v = edges
        nodes = torch.arange(n,device=h.device)
        virtual = torch.full_like(nodes,n)
        src = torch.cat((u,v,nodes,virtual))
        dst = torch.cat((v,u,virtual,nodes))
        attrs = torch.cat((edge,edge,self.virtual_edge.repeat_interleave(n,0).expand(batch,-1,-1)),1)
        key = self.src(h)[:,src] + self.dst(h)[:,dst] + self.edge(attrs)
        logits = (F.leaky_relu(key,.2).reshape(batch,-1,4,16) * self.att).sum(-1)
        ix = dst[None,:,None].expand_as(logits)
        # Stable segment softmax over incoming arcs of each node and head.
        maximum = h.new_full((batch,count,4),-torch.inf)
        maximum.scatter_reduce_(1,ix,logits.detach(),'amax')
        exp = (logits - maximum[:,dst]).exp()
        denom = h.new_zeros(batch,count,4).scatter_add_(1,ix,exp)
        alpha = exp / denom[:,dst]
        msg = self.message(torch.cat((h[:,src],attrs),-1)).reshape(batch,-1,4,16)
        agg = torch.zeros_like(h).index_add_(1,dst,(alpha[...,None]*msg).flatten(2))
        pair = torch.cat((h[:,u]+h[:,v], (h[:,u]-h[:,v]).abs(), edge),-1)
        return F.elu(self.norm_node(h+agg)), self.norm_edge(edge+self.update_edge(pair))


class E1(nn.Module):
    def __init__(self):
        super().__init__()
        self.node = nn.Linear(25,64)
        self.link = nn.Linear(8,32)
        self.global_token = nn.Parameter(torch.randn(1,1,64)*.02)
        self.layers = nn.ModuleList([EdgeAttention(), EdgeAttention()])
        self.out = nn.Linear(64,32)

    def forward(self, features, high, low=None):
        nodes, links = features.graph(high,low)
        h = torch.cat((self.node(nodes),self.global_token.expand(len(nodes),1,-1)),1)
        edge = self.link(links)
        for layer in self.layers:
            h, edge = layer(h,edge,features.edges)
        z = self.out(h[:,:-1])
        graph = torch.cat((z.mean(1),z.amax(1)),1)
        return z, edge, graph


class H1(nn.Module):
    def __init__(self, version=8, prior_alpha=.1, prior_threshold=.2, prior_clip=.6, residual_bound=.002):
        super().__init__()
        if version not in (7, 8):
            raise ValueError('Expected v7 or v8')
        if not (prior_alpha > 0 and residual_bound > 0 and
                prior_clip > prior_threshold + 2*residual_bound/prior_alpha):
            raise ValueError('Invalid prior or residual parameters')
        self.version = version
        self.alpha, self.threshold = prior_alpha, prior_threshold
        self.clip, self.bound = prior_clip, residual_bound
        self.encode = projection(109)
        self.stop = nn.Parameter(torch.randn(1,1,64)*.02)
        self.self_attention = nn.TransformerEncoderLayer(64,4,128,dropout=0.,
                                                         activation='gelu',batch_first=True)
        self.cross = nn.MultiheadAttention(64,4,kdim=32,vdim=32,batch_first=True)
        self.bias = nn.Linear(5,4)
        self.norm = nn.LayerNorm(64)
        self.fusion = nn.Sequential(nn.Linear(138,128),nn.GELU())
        self.value = head(128)
        self.advantage = head(128)
        if version == 8:
            self.advantage[-1].register_parameter('bias', None)
            nn.init.zeros_(self.advantage[-1].weight)
        self.queue = nn.Linear(128,32)

    def advantages(self, raw, score, diagnostics=None):
        if self.version == 7:
            return raw
        prior = F.pad(self.alpha*(self.threshold-score.clamp_max(self.clip)),(0,1))
        residual = self.bound*torch.tanh(raw/self.bound)
        if diagnostics is not None:
            diagnostics.update(raw=raw, prior=prior, residual=residual)
        return prior + residual

    def forward(self, f, h, z, graph, diagnostics=None):
        token, bias, score = f.requests(h,z)
        batch = len(token)
        mask = F.pad(h['eligible'],(0,1),value=True)
        x = torch.cat((self.encode(token),self.stop.expand(batch,1,-1)),1)
        x = self.self_attention(x,src_key_padding_mask=~mask)
        hosts = h['hosts']
        good = hosts.any(-1)
        # Avoid an all -inf attention row for padding. Its output is discarded.
        weights = self.bias(bias).masked_fill(~hosts[...,None],-torch.inf)
        weights = weights.masked_fill(~good[...,None,None],0.)
        dc = z[:,f.dc]
        context, _ = self.cross(x[:,:-1],dc,dc,need_weights=False,
                                attn_mask=weights.permute(0,3,1,2).flatten(0,1))
        real = self.norm(x[:,:-1]+context.masked_fill(~good[...,None],0.))
        tokens = torch.cat((real,x[:,-1:]),1)
        global_info = torch.cat((graph,h['workload']),1)[:,None].expand(-1,x.size(1),-1)
        fused = self.fusion(torch.cat((tokens,global_info),2))
        value = self.value(pool(fused,mask)[0])
        raw = self.advantage(fused).squeeze(-1)
        q = dueling(value,self.advantages(raw,score,diagnostics),mask)
        return q, real, score.masked_fill(~h['eligible'],torch.inf)

    def remaining(self, tokens, eligible, selected):
        mask = eligible.scatter(1,selected[:,None],False)
        pooled = self.queue(torch.cat(pool(tokens,mask),1))
        return pooled.masked_fill(~mask.any(1)[:,None],0.)


class L1(nn.Module):
    def __init__(self):
        super().__init__()
        self.state = projection(207)
        self.path = nn.Linear(64,32)
        self.action = projection(80)
        self.interact = nn.Sequential(nn.Linear(256,128),nn.GELU(),nn.Linear(128,64),nn.GELU())
        self.value = head(64)
        self.advantage = head(64)

    def forward(self, f, h, l, z, links, graph, queue):
        sel = l['selected']
        r = rows(sel)
        chain, length = h['chain'][r,sel], h['length'][r,sel]
        suffix = (f.pos > l['stage'][:,None]) & (f.pos < length[:,None])
        total = (f.dem[chain]*suffix[...,None]).sum(1) / f.dem_scale
        local = f.local(l['local'],chain,length)
        state = self.state(torch.cat((graph,z[r,l['current']],z[r,h['dest'][r,sel]],
                                     local,total,suffix.sum(1,keepdim=True)/5,h['workload'],queue),1))
        b,a,dest,path,hop,attr,load = f.actions_for(h,l,z,links)
        path = self.path(path).masked_fill((hop==0)[:,None],0.)
        action = self.action(torch.cat((dest,path,attr),1))
        st = state[b]
        sa = self.interact(torch.cat((st,action,st*action,(st-action).abs()),1))
        adv = graph.new_zeros(l['mask'].shape)
        adv[b,a] = self.advantage(sa).flatten()
        cost = torch.full_like(adv,torch.inf)
        cost[b,a] = load
        return dueling(self.value(state),adv,l['mask']),cost


class Agent(nn.Module):
    def __init__(self, version=8, **prior):
        super().__init__()
        self.encoder = E1()
        self.high = H1(version, **prior)
        self.low = L1()

    @classmethod
    def from_checkpoint(cls, state, device):
        version = state['version']
        options = {k:state['config'][k] for k in
                   ('prior_alpha','prior_threshold','prior_clip','residual_bound')} if version == 8 else {}
        model = cls(version, **options).to(device)
        model.load_state_dict(state['online'])
        return model

    def forward(self, f, high, low=None, queue=None, diagnostics=None):
        if low is None:
            z, _, graph = self.encoder(f,high)
            return self.high(f,high,z,graph,diagnostics)
        if queue is None:
            _, tokens, _ = self(f,high)
            queue = self.high.remaining(tokens,high['eligible'],low['selected'])
        return self.low(f,high,low,*self.encoder(f,high,low),queue)
