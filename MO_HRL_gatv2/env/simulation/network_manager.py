"""Scalar live usage with one atomic reservation and expiry event per SFC.

Intervals are half-open [start_slot, start_slot + holding_time). Latency is
only a QoS check; it never schedules resource acquisition or release.
"""
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
import heapq
import math
from numbers import Integral


class VNF:
    def __init__(self, cpu, ram, hdd, delay):
        self.cf, self.rf, self.hf, self.df = cpu, ram, hdd, delay


@dataclass(frozen=True)
class Reservation:
    start: int
    finish: int
    # Immutable amounts, including repeated traversals/placements.
    edges: tuple
    nodes: tuple


class Manager:
    resource_schema = 'simultaneous_holding_v1'

    def __init__(self, network, VNFs):
        self.network, self.F = network, VNFs
        self.time_slot = 0
        self.operating = []
        self._sequence = 0

    def reset(self):
        self.network.reset_usage()
        self.operating.clear()
        self.time_slot = 0
        self._sequence = 0

    def max_cost(self, requests):
        rates = [max((sum(self.network.G.nodes[u][f'{r}_cost'] * getattr(vnf, f'{r}f')
                          for r in 'crh') for u in vnf.df), default=0.0) for vnf in self.F]
        return sum(req.holding_time * sum(rates[i] for i in req.Fr) for req in requests)

    def get_cost(self, sfc):
        rate = sum(self.network.G.nodes[u][f'{r}_cost'] * getattr(self.F[i], f'{r}f')
                   for i, u in zip(sfc.request.Fr, sfc.F_nodes) for r in 'crh')
        return sfc.request.holding_time * rate

    def get_delay(self, sfc):
        G = self.network.G
        return (sum(G[u][v]['dl'] for u, v in zip(sfc.route_nodes, sfc.route_nodes[1:]))
                + sum(self.F[i].df[u] + G.nodes[u]['d']
                      for i, u in zip(sfc.request.Fr, sfc.F_nodes)))

    def check_deploy_vnf(self, node, vnf):
        return all(self.network.G.nodes[node][f'{r}_use'] + getattr(vnf, f'{r}f')
                   <= self.network.G.nodes[node][f'{r}_cap'] + 1e-9 for r in 'crh')

    def commit_resources(self, edges, dcs, holding_time):
        """Validate the whole trial first; a failed commit changes nothing.

        edges: (u, v, bandwidth); dcs: (node, VNF). No future reservations.
        Multiple uses of an undirected link share its capacity.
        """
        if isinstance(holding_time, bool) or not isinstance(holding_time, Integral) or holding_time < 1:
            raise ValueError('holding_time must be a positive integer')
        edge_usage, node_usage = defaultdict(float), defaultdict(float)
        G = self.network.G
        for u, v, amount in edges:
            if not G.has_edge(u, v) or not math.isfinite(amount) or amount < 0:
                raise ValueError('Invalid link reservation')
            edge_usage[tuple(sorted((u, v)))] += amount
        for node, vnf in dcs:
            if node not in vnf.df or not G.nodes[node]['server']:
                raise ValueError('Incompatible VNF placement')
            for r in 'crh':
                amount = getattr(vnf, f'{r}f')
                if not math.isfinite(amount) or amount < 0:
                    raise ValueError('Invalid VNF resource demand')
                node_usage[(node, r)] += amount
        for (u, v), amount in edge_usage.items():
            if G[u][v]['b_use'] + amount > G[u][v]['b_cap'] + 1e-9:
                raise ValueError(f'Bandwidth capacity exceeded on {(u, v)}')
        for (node, r), amount in node_usage.items():
            if G.nodes[node][f'{r}_use'] + amount > G.nodes[node][f'{r}_cap'] + 1e-9:
                raise ValueError(f'{r} capacity exceeded on DC {node}')
        reservation = Reservation(self.time_slot, self.time_slot + int(holding_time),
                                  tuple((u, v, a) for (u, v), a in edge_usage.items()),
                                  tuple((u, r, a) for (u, r), a in node_usage.items()))
        for u, v, amount in reservation.edges:
            G[u][v]['b_use'] += amount
        for node, r, amount in reservation.nodes:
            G.nodes[node][f'{r}_use'] += amount
        heapq.heappush(self.operating, (reservation.finish, self._sequence, reservation))
        self._sequence += 1
        return reservation

    def deploy(self, sfc):
        if sfc.start != self.time_slot or sfc.start != sfc.request.arrival:
            raise ValueError('Deploy only at the current arrival slot; late admission/retry is not allowed')
        req, route = sfc.request, sfc.route_nodes
        if not route or route[0] != req.st or route[-1] != req.d:
            raise ValueError('Route must connect the request endpoints')
        if len(sfc.F_nodes) != len(req.Fr):
            raise ValueError('Every VNF must be placed')
        # DC order must occur along the route; co-located VNFs are allowed.
        pos = 0
        for i, dc in zip(req.Fr, sfc.F_nodes):
            if dc not in self.F[i].df:
                raise ValueError('Incompatible VNF placement')
            try:
                pos = route.index(dc, pos)
            except ValueError as exc:
                raise ValueError('VNF order does not follow the route') from exc
        if self.get_delay(sfc) > req.dr + 1e-9:
            raise ValueError(f'delay_max exceeded for request {req.idx}')
        return self.commit_resources(
            [(u, v, req.br) for u, v in zip(route, route[1:])],
            [(u, self.F[i]) for i, u in zip(req.Fr, sfc.F_nodes)], req.holding_time)

    def advance_to(self, slot):
        if isinstance(slot, bool) or not isinstance(slot, Integral) or slot < self.time_slot:
            raise ValueError('Time must move forward to an integer slot')
        # All expiries at the boundary happen BEFORE admissions in that slot.
        while self.operating and self.operating[0][0] <= slot:
            _, _, reservation = heapq.heappop(self.operating)
            for u, v, amount in reservation.edges:
                self.network.G[u][v]['b_use'] -= amount
                if abs(self.network.G[u][v]['b_use']) < 1e-9:
                    self.network.G[u][v]['b_use'] = 0.0
            for u, r, amount in reservation.nodes:
                self.network.G.nodes[u][f'{r}_use'] -= amount
                if abs(self.network.G.nodes[u][f'{r}_use']) < 1e-9:
                    self.network.G.nodes[u][f'{r}_use'] = 0.0
        self.time_slot = int(slot)

    def advance(self):
        self.advance_to(self.time_slot + 1)

    def check_SFCs_errors(self, SFCs):
        """Replay a full solution on a clean network, without mutating this manager."""
        replay = deepcopy(self)
        replay.reset()
        seen = set()
        for sfc in sorted(SFCs, key=lambda x: x.start):
            if sfc.request.idx in seen:
                raise ValueError('Request deployed more than once')
            seen.add(sfc.request.idx)
            replay.advance_to(sfc.start)
            replay.deploy(sfc)
            if not replay.network.check_network_capacity():
                raise ValueError('Capacity violation')
        if replay.operating:
            replay.advance_to(max(x[0] for x in replay.operating))
        if not replay.network.check_network_capacity():
            raise ValueError('Invalid usage after final expiry')
        return True
