"""Batched holding-time SFC environment. Runtime state and traffic live on device.

CPU loops orchestrate batched tensor operations; no Python loop over environments,
requests, nodes or edges in step/mask. A 21-bucket release calendar is internal
accounting. The optional LSTM observation reads its next 20 availability slots.
"""
import torch
from env_schema import LOCAL_FIELDS, ModelConfig
from request_gen import generate_traffic

ACTION_RULE = "deadend_abort_complete_next_v1"


class GPUEnvironment:
    def __init__(self, topology, traffic, arrival_rate=15., debug=False, optional_abort=False):
        self.topology,self.traffic,self.debug = topology,traffic,debug
        # Legacy opt-in exists only for explicit baseline comparisons.
        self.optional_abort = optional_abort
        self.device = topology['capacity'].device
        self.B,self.slots,self.width = traffic['valid'].shape
        self.D,self.E = len(topology['capacity']),len(topology['bandwidth'])
        self.K = topology['path_exists'].shape[-1]
        self.config = ModelConfig(self.D,self.E,self.K)
        self.special = self.config.action_count-1
        self.rate = max(1.,arrival_rate)
        self.delay_scale = max(1.,float(topology['typical_time'].max())*2.2)
        self.rows = torch.arange(self.B,device=self.device)
        self.candidate_bank = self._initial_candidates()
        self.reset()

    def zeros(self,*shape,dtype=torch.float32):
        return torch.zeros(*shape,device=self.device,dtype=dtype)

    def reset(self):
        self.slot = self.zeros(self.B,dtype=torch.long)
        self.done = self.zeros(self.B,dtype=torch.bool)
        self.active = self.zeros(self.B,dtype=torch.bool)
        self.selected = self.zeros(self.B,dtype=torch.long)
        self.pending = self.traffic['valid'][:,0].clone()
        self.live_dc = self.zeros(self.B,self.D,3)
        self.live_edge = self.zeros(self.B,self.E+1)  # last edge is padding sentinel
        self.temp_dc = torch.zeros_like(self.live_dc)
        self.temp_edge = torch.zeros_like(self.live_edge)
        self.release_dc = self.zeros(self.B,21,self.D,3)
        self.release_edge = self.zeros(self.B,21,self.E+1)
        self.stage = self.zeros(self.B,dtype=torch.long)
        self.current = self.zeros(self.B,dtype=torch.long)
        self.delay = self.zeros(self.B)
        self.complete = self.zeros(self.B,dtype=torch.bool)
        self.history = torch.full((self.B,5),-1.,device=self.device)
        self.resolved = self.zeros(self.B)
        self.accepted = self.zeros(self.B)
        self.accepted_slot = self.zeros(self.B)
        self.cost = self.zeros(self.B)
        self.accepted_delay = self.zeros(self.B)
        self.accepted_holding = self.zeros(self.B)
        self.reward_bank = self.zeros(self.B,self.slots,self.width)
        self.advance_empty_slots()

    def _initial_candidates(self):
        t,s = self.traffic,self.topology
        shape = t['length'].shape
        out = self.zeros(*shape,len(LOCAL_FIELDS))
        out[...,0] = s['node_feature'][t['source']]
        out[...,1] = s['node_feature'][t['dest']]
        out[...,2] = out[...,0]
        chain_mask = torch.arange(5,device=self.device) < t['length'][...,None]
        out[...,3:8] = torch.where(chain_mask,(t['chain']+1)/len(s['demands']),-1.)
        out[...,8:13] = -1
        out[...,13] = t['bandwidth']/s['metadata'].get('bandwidth_range',[0.,10.])[1]
        out[...,14] = t['holding']/20
        out[...,15] = t['limit']/self.delay_scale
        out[...,17] = out[...,15]
        out[...,20] = (t['chain'][...,0]+1)/len(s['demands'])
        out[...,21:24] = s['demands'][t['chain'][...,0]]/s['capacity'].mean(0)
        return out

    def request(self,name):
        return self.traffic[name][self.rows,self.slot.clamp_max(self.slots-1),self.selected]

    def ready(self):
        return ~self.active & ~self.done & self.pending.any(-1)

    def advance_empty_slots(self):
        # Environments advance independently. Global while only orchestrates batches.
        empty = ~self.done & ~self.active & ~self.pending.any(-1)
        while bool(empty.any()):
            self.slot += empty.long()
            self.done |= self.slot >= self.slots
            expiry = self.slot % 21
            dc = self.release_dc[self.rows,expiry]
            edge = self.release_edge[self.rows,expiry]
            self.live_dc -= dc*empty[:,None,None]
            self.live_edge -= edge*empty[:,None]
            self.live_dc.clamp_min_(0)
            self.live_edge.clamp_min_(0)
            self.release_dc[self.rows,expiry] = torch.where(empty[:,None,None],0.,dc)
            self.release_edge[self.rows,expiry] = torch.where(empty[:,None],0.,edge)
            arrivals = self.traffic['valid'][self.rows,self.slot.clamp_max(self.slots-1)]
            self.pending = torch.where(empty[:,None],arrivals & ~self.done[:,None],self.pending)
            self.accepted_slot = torch.where(empty,0.,self.accepted_slot)
            empty = ~self.done & ~self.active & ~self.pending.any(-1)

    def context(self):
        t,s = self.traffic,self.topology
        slot = self.slot.clamp_max(self.slots-1)
        count = t['counts'][self.rows,slot].clamp_min(1)
        pending = self.pending.sum(-1)
        arrived = (t['counts']*(torch.arange(self.slots,device=self.device)[None,:]
                                  <= slot[:,None])).sum(-1).clamp_min(1)
        def pending_mean(name,scale):
            return (t[name][self.rows,slot]*self.pending).sum(-1)/pending.clamp_min(1)/scale
        workload = torch.stack((slot/max(1,self.slots-1),pending/count,
                     (count-pending)/count,self.accepted_slot/count,
                     arrived/(self.rate*self.slots),self.resolved/arrived,self.accepted/arrived,
                     (t['bandwidth'][self.rows,slot]*self.pending).sum(-1)/(self.topology['metadata'].get('bandwidth_range',[0.,10.])[1]*self.rate),
                     pending_mean('length',5),pending_mean('holding',20)),dim=-1)
        dc = (s['capacity']-self.live_dc-self.temp_dc)/s['capacity']
        edge = (s['bandwidth']-self.live_edge[:,:self.E]-self.temp_edge[:,:self.E])/s['bandwidth']
        return torch.cat((dc.flatten(1),edge,workload),dim=-1)

    def high_inputs(self):
        slot = self.slot.clamp_max(self.slots-1)
        return self.context(),self.candidate_bank[self.rows,slot],self.pending.clone()

    def resource_calendar(self, rows=None):
        """Committed availability at t..t+19, assuming no new allocations.

        Current-slot releases have already been applied. Ring bucket t+20 is
        deliberately outside the 20-frame observation, not folded into t.
        No future arrivals, policies or current tentative allocations are read.
        """
        rows = self.rows if rows is None else rows
        offsets = torch.arange(20, device=self.device)
        buckets = (self.slot[rows, None]+offsets[None, :]) % 21
        dc_release = self.release_dc[rows[:, None], buckets].clone()
        edge_release = self.release_edge[rows[:, None], buckets, :self.E].clone()
        dc_release[:, 0] = 0
        edge_release[:, 0] = 0
        dc = (self.topology['capacity']-self.live_dc[rows, None]+dc_release.cumsum(1))/self.topology['capacity']
        edge = (self.topology['bandwidth']-self.live_edge[rows, None, :self.E]+edge_release.cumsum(1))/self.topology['bandwidth']
        return torch.cat((dc.flatten(2), edge), -1)

    def select(self, actions, valid):
        if self.debug:
            assert torch.all(~valid | self.ready())
            assert torch.all(~valid | self.pending[self.rows,actions])
        self.selected = torch.where(valid,actions,self.selected)
        self.current = torch.where(valid,self.request('source'),self.current)
        self.stage = torch.where(valid,0,self.stage)
        self.delay = torch.where(valid,0.,self.delay)
        self.complete &= ~valid
        self.history[valid] = -1
        self.active |= valid

    def observation(self):
        local = self.candidate_bank[self.rows,self.slot.clamp_max(self.slots-1),self.selected].clone()
        local[:,2] = self.topology['node_feature'][self.current]
        local[:,8:13] = self.history
        local[:,16] = self.delay/self.delay_scale
        local[:,17] = (self.request('limit')-self.delay)/self.delay_scale
        local[:,18] = self.stage/5
        local[:,19] = self.complete.float()
        next_type = self.request('chain').gather(1,self.stage.clamp_max(4)[:,None]).squeeze(1)
        placing = self.stage < self.request('length')
        local[:,20] = torch.where(placing,(next_type+1)/len(self.topology['demands']),-1.)
        local[:,21:24] = (self.topology['demands'][next_type]/self.topology['capacity'].mean(0))*placing[:,None]
        return torch.cat((self.context(),local),dim=-1)

    def action_mask(self):
        s = self.topology
        destinations = torch.cat((s['dc_nodes'][None,:].expand(self.B,-1),self.request('dest')[:,None]),dim=1)
        indices = s['path_indices'][self.current[:,None],destinations]
        residual = s['bandwidth'][None,:]-self.live_edge[:,:self.E]-self.temp_edge[:,:self.E]
        residual = torch.cat((residual,torch.full((self.B,1),torch.inf,device=self.device)),dim=1)
        available = residual[self.rows[:,None,None,None],indices]
        routes = (available+1e-5 >= self.request('bandwidth')[:,None,None,None]).all(-1)
        routes &= s['path_exists'][self.current[:,None],destinations]
        vnf = self.request('chain').gather(1,self.stage.clamp_max(4)[:,None]).squeeze(1)
        demand = s['demands'][vnf]
        dc_ok = ((s['capacity']-self.live_dc-self.temp_dc)+1e-5 >= demand[:,None,:]).all(-1)
        processing = torch.cat((s['processing'][vnf],self.zeros(self.B,1)),dim=1)
        path_delay = s['path_delay'][self.current[:,None],destinations]
        routes &= self.delay[:,None,None]+path_delay+processing[:,:,None] <= self.request('limit')[:,None,None]+1e-6
        placing = self.stage < self.request('length')
        allowed_dest = torch.cat((dc_ok & placing[:,None],(~placing)[:,None]),dim=1)
        routes &= allowed_dest[:,:,None] & (self.active & ~self.complete)[:,None,None]
        placement = routes.flatten(1)
        # Complete/inactive rows have no route actions. No implicit termination:
        # the collector must still execute the special action via step().
        special = ~placement.any(-1)
        if self.optional_abort:
            special = torch.ones_like(special)
        return torch.cat((placement,special[:,None]),dim=1)

    def step(self, actions, mask=None):
        valid = self.active.clone()
        mask = self.action_mask() if mask is None else mask
        if self.debug:
            assert torch.all(~valid | mask[self.rows,actions]), 'Invalid placement action'
        special = valid & (actions == self.special)
        accept = special & self.complete
        reward = accept.float()
        move = valid & ~special
        group = (actions//self.K).clamp_max(self.D)
        option = actions % self.K
        dc_index = group.clamp_max(self.D-1)
        destination = torch.where(group < self.D,self.topology['dc_nodes'][dc_index],self.request('dest'))
        path = self.topology['path_indices'][self.current,destination,option]
        amounts = (move[:,None] & (path != self.E))*self.request('bandwidth')[:,None]
        self.temp_edge.scatter_add_(1,path,amounts)
        is_placement = move & (group < self.D)
        vnf = self.request('chain').gather(1,self.stage.clamp_max(4)[:,None]).squeeze(1)
        self.temp_dc[self.rows,dc_index] += self.topology['demands'][vnf]*is_placement[:,None]
        processing = self.topology['processing'][vnf,dc_index]
        processing = torch.where(is_placement,processing,0.)
        self.delay += torch.where(move,self.topology['path_delay'][self.current,destination,option]+processing,0.)
        previous = self.history[self.rows,self.stage.clamp_max(4)]
        # Encode full (DC,path) action index, not just the DC: history distinguishes routes.
        self.history[self.rows,self.stage.clamp_max(4)] = torch.where(
            is_placement,(actions+1)/(self.D*self.K),previous)
        self.current = torch.where(move,destination,self.current)
        self.stage += is_placement.long()
        self.complete |= move & (group == self.D)
        # Commit atomically on next. Abort just discards the current shadow state.
        held_dc = self.temp_dc * accept[:,None,None]
        held_edge = self.temp_edge * accept[:,None]
        self.live_dc += held_dc
        self.live_edge += held_edge
        expiry = (self.slot+self.request('holding')) % 21
        self.release_dc[self.rows,expiry] += held_dc
        self.release_edge[self.rows,expiry] += held_edge
        self.cost += (held_dc*self.topology['costs']).sum((1,2))*self.request('holding')
        self.accepted_delay += self.delay*accept
        self.accepted_holding += self.request('holding')*accept
        self.accepted += reward
        self.accepted_slot += reward
        self.resolved += special.float()
        self.reward_bank[self.rows,self.slot.clamp_max(self.slots-1),self.selected] += reward
        self.pending[self.rows,self.selected] &= ~special
        self.temp_dc *= (~special)[:,None,None]
        self.temp_edge *= (~special)[:,None]
        self.active &= ~special
        if self.debug:
            assert torch.all(self.live_dc+self.temp_dc <= self.topology['capacity']+1e-4)
            assert torch.all(self.live_edge[:,:self.E]+self.temp_edge[:,:self.E] <= self.topology['bandwidth']+1e-4)
            assert torch.all(self.temp_edge[:,-1] == 0)
        return reward,special

    def metrics(self):
        total = self.traffic['counts'].sum(-1)
        return dict(requests=total,accepted=self.accepted,
                    acceptance_rate=self.accepted/total.clamp_min(1),
                    cost_per_request=self.cost/total.clamp_min(1),
                    cost_per_accepted=self.cost/self.accepted.clamp_min(1),
                    delay_per_accepted=self.accepted_delay/self.accepted.clamp_min(1),
                    holding_per_accepted=self.accepted_holding/self.accepted.clamp_min(1))
