"""Request latency is independent of its session lifetime in simulation slots."""
import math
from numbers import Integral


class Request:
    def __init__(self, idx, arrival_time, start, dest, Fr, bandwidth, delay, *, holding_time):
        if isinstance(arrival_time, bool) or not isinstance(arrival_time, Integral) or arrival_time < 0:
            raise ValueError('arrival_time must be a nonnegative integer slot')
        if isinstance(holding_time, bool) or not isinstance(holding_time, Integral) or holding_time < 1:
            raise ValueError('holding_time must be a positive integer number of slots')
        if not math.isfinite(delay) or delay < 0:
            raise ValueError('delay_max must be finite and nonnegative (latency units)')
        if not math.isfinite(bandwidth) or bandwidth < 0:
            raise ValueError('bandwidth must be finite and nonnegative')
        self.idx = idx
        self.arrival = int(arrival_time)
        self.st, self.d = start, dest
        self.Fr = list(Fr)
        self.br, self.dr = bandwidth, delay
        self.holding_time = int(holding_time)


class SFC:
    def __init__(self, request, start=None):
        self.request = request
        self.start = request.arrival if start is None else start
        self.route_nodes = []
        self.F_nodes = []

    @property
    def finish(self):
        return self.start + self.request.holding_time

    def to_dict(self):
        return {'start': self.start, 'finish': self.finish,
                'route': self.route_nodes, 'servers': self.F_nodes}

    @classmethod
    def from_dict(cls, request, info):
        sfc = cls(request, info['start'])
        sfc.route_nodes = list(info['route'])
        sfc.F_nodes = list(info['servers'])
        return sfc
