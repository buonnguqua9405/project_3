"""Topology-local constants, resource-aware suffix bounds and v7 features."""
import torch
from torch.nn.functional import pad


def gather_edges(table, ids, fill):
    """table [B,E], ids [B,...], E denotes padding."""
    return pad(table, (0, 1), value=fill).gather(1, ids.flatten(1)).view_as(ids)


def rows(x):
    return torch.arange(len(x), device=x.device)


class Features:
    def __init__(self, s):
        self.s = s
        self.dc = dc = s['dc_nodes']
        self.device = dc.device
        self.d = len(dc)
        self.n = s['metadata']['nodes']
        self.e = len(s['bandwidth'])
        self.k = s['path_exists'].size(-1)
        self.actions = (self.d + 1) * self.k
        self.scale = max(1., float(s['typical_time'].max()) * 2.2)
        self.dem = s['demands']
        self.cap = s['capacity']
        self.proc = s['processing']
        self.bw = s['bandwidth']
        self.ids = s['path_indices']
        self.delay = s['path_delay'].masked_fill(~s['path_exists'], torch.inf)
        self.pos = torch.arange(5, device=self.device)
        self.destinations = torch.arange(self.d + 1, device=self.device)
        self.edges = torch.as_tensor(s['metadata']['edges'], device=self.device).T.contiguous()
        u, v = self.edges
        direct = self.ids[u, v]
        one = (direct[..., 0] == torch.arange(self.e, device=self.device)[:, None])
        one &= (direct != self.e).sum(-1) == 1
        edge_delay = self.delay[u, v].masked_fill(~one, torch.inf).amin(1)
        if not torch.isfinite(edge_delay).all():
            raise ValueError("Missing direct physical link delay")
        self.ed = edge_delay / edge_delay.max().clamp_min(1e-8)
        dist = edge_delay.new_full((self.n, self.n), torch.inf)
        dist[u, v] = dist[v, u] = edge_delay
        dist.fill_diagonal_(0)
        for j in range(self.n):
            dist = torch.minimum(dist, dist[:, j:j+1] + dist[j:j+1])
        self.dist = dist
        self.pair = dc[:, None], dc[None, :]
        self.mid_ids = self.ids[self.pair]
        self.mid_delay = self.delay[self.pair].double()
        self.degree = torch.bincount(self.edges.flatten(), minlength=self.n).float()
        self.base = self.cap.new_zeros(self.n, 25)
        self.base[dc, 0] = 1.
        self.base[dc, 1:4] = self.cap / self.cap.amax(0).clamp_min(1e-8)
        self.base[:, 7] = self.degree / self.degree.max().clamp_min(1)
        self.base[:, 10].index_add_(0, self.edges.flatten(), self.ed.repeat(2))
        self.base[:, 10] /= self.degree.clamp_min(1)
        valid = self.proc.isfinite()
        proc = self.proc.masked_fill(~valid, 0.)
        self.base[dc, 12] = proc.sum(0) / valid.sum(0).clamp_min(1) / proc.max().clamp_min(1e-8)
        self.dem_scale = self.dem.amax(0).clamp_min(1e-8) * 5
        self.mean_cap = self.cap.mean(0).clamp_min(1e-8)

    def graph(self, high, low=None):
        dc, edge = high['free'], high['bw']
        temp = torch.zeros_like(edge) if low is None else low['te']
        if low is not None:
            dc = dc - low['td']
        ratio = (edge - temp) / self.bw
        cal = high['cal']
        b = len(dc)
        node = self.base.expand(b, -1, -1).clone()
        node[:, self.dc, 4:7] = dc / self.cap
        node[:, self.dc, 13:] = cal[:, :, :3*self.d].reshape(b, 4, self.d, 3).transpose(1, 2).flatten(2)
        idx = self.edges.flatten().expand(b, -1)
        values = ratio.repeat(1, 2)
        node[:, :, 8].scatter_add_(1, idx, values)
        node[:, :, 8] /= self.degree.clamp_min(1)
        node[:, :, 9].scatter_reduce_(1, idx, values, 'amin', include_self=False)
        node[:, :, 11].scatter_reduce_(1, idx, 1-values, 'amax', include_self=False)
        static = torch.stack(((self.bw / self.bw.max()).expand_as(edge), ratio,
                              self.ed.expand_as(edge), temp / self.bw), -1)
        return node, torch.cat((static, cal[:, :, 3*self.d:].transpose(1, 2)), -1)

    def bounds(self, free, bw, batches, dest, chain, length, demand, stage):
        """J[stage+2, DC] after current placement. Share path bottlenecks across W."""
        mid = pad(bw, (0, 1), value=torch.inf)[:, self.mid_ids].amin(-1)
        out = []
        for start in range(0, len(batches), 128):
            part = slice(start, start + 128)
            r, need = batches[part], demand[part]
            pair = self.dc[None, :], dest[part, None]
            last = gather_edges(bw[r], self.ids[pair], torch.inf).amin(-1)
            bound = self.delay[pair].double().masked_fill(last + 1e-5 < need[:, None, None], torch.inf).amin(2)
            mat = self.mid_delay.masked_fill(mid[r] + 1e-5 < need[:, None, None, None], torch.inf).amin(-1)
            available = free[r] + 1e-5
            for j in range(4, 0, -1):
                f = chain[part, j]
                fit = (available >= self.dem[f, None]).all(-1)
                tail = (bound + self.proc[f].double()).masked_fill(~fit, torch.inf)
                next_bound = (mat + tail[:, None]).amin(-1)
                take = (length[part] > j) & (stage[part] < j)
                bound = torch.where(take[:, None], next_bound, bound)
            out.append(bound)
        return torch.cat(out)

    def high_snapshot(self, env, r):
        t = env.traffic
        slot = env.slot[r]
        h = dict(free=self.cap-env.live_dc[r], bw=self.bw-env.live_edge[r, :self.e],
                 cal=env.resource_calendar(r)[:, [1, 5, 10, 19]],
                 workload=env.context()[r, -10:], local=env.candidate_bank[r, slot])
        for name in ('source','dest','length','chain','bandwidth','limit','holding'):
            h[name] = t[name][r, slot]
        pend = env.pending[r]
        b, w = pend.nonzero(as_tuple=True)
        chain = h['chain'][b, w]
        need = h['bandwidth'][b, w]
        tail = self.bounds(h['free'], h['bw'], b, h['dest'][b,w], chain,
                           h['length'][b,w], need, torch.zeros_like(b))
        pair = h['source'][b,w,None], self.dc[None, :]
        path_bw = gather_edges(h['bw'][b], self.ids[pair], torch.inf).amin(-1)
        ok = path_bw + 1e-5 >= need[:, None, None]
        fit = (h['free'][b] + 1e-5 >= self.dem[chain[:, 0], None]).all(-1)
        path = self.delay[pair].double().masked_fill(~ok, torch.inf).amin(-1)
        cost = path + self.proc[chain[:, 0]].double() + tail
        slack = h['limit'][b,w,None].double() - cost.masked_fill(~fit, torch.inf)
        if torch.isnan(slack).any():
            raise ValueError("Invalid DP bound")
        h['hosts'] = pend.new_zeros(*pend.shape, self.d)
        h['hosts'][b,w] = slack >= -1e-5
        h['eligible'] = h['hosts'].any(-1)
        h['slack'] = h['limit'].new_zeros(pend.shape)
        h['slack'][b,w] = slack.amax(-1).clamp_min(-self.scale).float()
        return h

    def low_snapshot(self, env, r, raw):
        stage, current = env.stage[r], env.current[r]
        length, chain = env.request('length')[r], env.request('chain')[r]
        dest = env.request('dest')[r]
        need = env.request('bandwidth')[r]
        bound = self.bounds(self.cap-env.live_dc[r]-env.temp_dc[r],
                            self.bw-env.live_edge[r,:self.e]-env.temp_edge[r,:self.e],
                            rows(r), dest, chain, length, need, stage)
        f = chain[rows(r), stage.clamp_max(4)]
        remain = env.request('limit')[r].double() - env.delay[r].double()
        cost = self.delay[current[:, None], self.dc].double()
        cost = cost + (self.proc[f].double() + bound)[:, :, None]
        mask = raw[r, :-1].clone()
        mask[:, :self.d*self.k] &= (cost <= remain[:, None, None] + 1e-5).flatten(1)
        return dict(mask=mask, bound=bound.float(), selected=env.selected[r], stage=stage,
                    current=current, delay=env.delay[r], td=env.temp_dc[r],
                    te=env.temp_edge[r,:self.e], local=env.observation()[r,-24:])

    def local(self, x, chain, length):
        real = self.pos < length[..., None]
        resources = self.dem[chain] / self.mean_cap * real[..., None]
        return torch.cat((torch.zeros_like(x[..., :3]), resources.flatten(-2),
                          (x[..., 8:13] >= 0).float(), x[..., 13:20], x[..., 21:]), -1)

    def requests(self, h, z):
        chain, n = h['chain'], h['length']
        real = self.pos < n[..., None]
        f = chain[..., 0]
        src, dst = h['source'], h['dest']
        total = (self.dem[chain] * real[..., None]).sum(-2)
        score = (total / self.cap.sum(0)).sum(-1) * h['holding']
        norm = total / self.dem_scale
        slack = h['free'][:, None] - self.dem[f][:, :, None]
        fit = ((slack >= -1e-5).all(-1) & self.proc[f].isfinite()).float().mean(-1)
        proc = self.proc.amin(1)[chain].masked_fill(~real, 0.).sum(-1)
        local = self.local(h['local'], chain, n)
        extra = torch.stack((local[..., 23]*local[...,24], n/5, self.dist[src,dst]/self.scale,
                             fit, proc/self.scale, h['slack']/self.scale), -1)
        b = rows(n)[:, None]
        token = torch.cat((local, norm, norm * local[...,24:25],
                           extra, z[b,src], z[b,dst]), -1)
        pair = src[:, :, None], self.dc
        bottleneck = gather_edges(h['bw'], self.ids[pair], torch.inf).amin(-1)
        ok = (bottleneck + 1e-5 >= h['bandwidth'][:,:,None,None]) & self.s['path_exists'][pair]
        ratio = ok.sum(-1) / self.s['path_exists'][pair].sum(-1).clamp_min(1)
        bias = torch.cat((slack/self.cap, (self.proc[f]/self.scale).unsqueeze(-1),
                          ratio.unsqueeze(-1)), -1)
        return token.masked_fill(~h['eligible'][..., None], 0.), bias.masked_fill(~h['hosts'][...,None],0.), score

    def actions_for(self, h, l, z, links):
        # Evaluate only valid pairs, then scatter their advantages back to a dense Q.
        b, a = l['mask'].nonzero(as_tuple=True)
        i = l['selected'][b]
        group, k = a // self.k, a % self.k
        last = group == self.d
        dc = group.clamp_max(self.d-1)
        dst = torch.where(last, h['dest'][b,i], self.dc[dc])
        pair = l['current'][b], dst, k
        ids = self.ids[pair]
        valid = ids != self.e
        safe = ids.clamp_max(self.e-1)
        hop = valid.sum(-1)
        enc = links[b[:,None], safe]
        mean = (enc * valid[...,None]).sum(1) / hop.clamp_min(1)[:,None]
        peak = enc.masked_fill(~valid[...,None], -torch.inf).amax(1).masked_fill((hop==0)[:,None],0.)
        residual = (h['bw']-l['te'])[b[:,None],safe]
        before = residual / self.bw[safe]
        need = h['bandwidth'][b,i]
        after = (residual-need[:,None]) / self.bw[safe]

        def stats(ratio):
            util = (1-ratio).masked_fill(~valid, 0.)
            minimum = ratio.masked_fill(~valid,1.).amin(1)
            return minimum, util.sum(1)/hop.clamp_min(1), 1-minimum

        f = h['chain'][b,i,l['stage'][b].clamp_max(4)]
        free = (h['free'][b,dc]-l['td'][b,dc]-self.dem[f])/self.cap[dc]
        free = free.masked_fill(last[:,None],0.)
        proc = self.proc[f,dc].masked_fill(last,0.)
        delay = self.delay[pair]
        budget = h['limit'][b,i] - l['delay'][b] - delay - proc
        lb = l['bound'][b,dc].masked_fill(last,0.)
        bottleneck = residual.masked_fill(~valid,torch.inf).amin(1)
        adequacy = (bottleneck / need.clamp_min(1e-6)).clamp(0,100).log1p()
        path = torch.stack((delay/self.scale, hop/ids.size(-1), *stats(before), budget/self.scale),1)
        post = torch.stack((*stats(after), lb/self.scale, (budget-lb)/self.scale, last.float(), adequacy),1)
        attr = torch.cat((path, free, post),1)
        # Match the reference baseline's operation order, including float32 ties.
        used = h['live_dc'] if 'live_dc' in h else self.cap - h['free']
        dc_load = ((used[b,dc]+l['td'][b,dc]+self.dem[f])/self.cap[dc]).amax(1)
        edge_used = h['live_edge'] if 'live_edge' in h else self.bw - h['bw']
        link_load = ((edge_used+l['te'])[b[:,None],safe]+need[:,None])/self.bw[safe]
        load = torch.maximum(dc_load.masked_fill(last,0.),link_load.masked_fill(~valid,0.).amax(1))
        return b, a, z[b,dst], torch.cat((mean,peak),1), hop, attr, load
