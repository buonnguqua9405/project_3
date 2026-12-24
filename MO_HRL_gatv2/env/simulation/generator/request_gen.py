"""Demand-first traffic. The calibration sample is independent of traffic and policy."""
import math
import random
from functools import lru_cache
from statistics import median

import networkx as nx
import numpy as np

from simulation.requests import Request

# Multipliers of a typical end-to-end latency for this chain length and OD distance.
PROFILES = {'tight': (0.75, 1.0), 'regular': (1.0, 1.5), 'relaxed': (1.5, 2.2)}


def generate_requests(scheme, manager, time=10, arrival_rate=15, segments=(0.5, 0.3, 0.2),
                      bandwidth=(0, 5), delay_ratio=None, *, deadline_profile='mixed'):
    if deadline_profile not in (*PROFILES, 'mixed'):
        raise ValueError('Unknown deadline profile')
    if arrival_rate < 0 or not math.isfinite(arrival_rate):
        raise ValueError('arrival_rate must be finite and nonnegative')
    graph = manager.network.G
    switches = manager.network.switch_nodes
    if len(switches) < 2:
        raise ValueError('Need at least two switches for distinct endpoints')
    hops = dict(nx.all_pairs_shortest_path_length(graph))
    travel = dict(nx.all_pairs_dijkstra_path_length(graph, weight='dl'))
    od_by_hops = {}
    for src in switches:
        for dst in switches:
            if src != dst:
                od_by_hops.setdefault(hops[src][dst], []).append((src, dst))

    @lru_cache(maxsize=None)
    def typical_time(length, distance):
        # Separate reproducible calibration stream. No evaluated request or
        # heuristic solution determines its own deadline.
        rng = random.Random(f'calibration-v1/{length}/{distance}')
        times = []
        for _ in range(128):
            node, dst = rng.choice(od_by_hops[distance])
            duration = 0.0
            for _ in range(length):
                vnf = rng.choice(manager.F)
                dc = rng.choice(list(vnf.df))
                duration += travel[node][dc] + vnf.df[dc] + graph.nodes[dc]['d']
                node = dc
            times.append(duration + travel[node][dst])
        return median(times)

    counts = np.random.poisson(arrival_rate, time)
    deadline_rng = random.Random(random.getrandbits(64))
    # Isolated stream: adding holding times does not change existing demand/SLA draws.
    holding_rng = random.Random('holding-v1/' + repr(random.getstate()))
    requests = []
    for slot, count in enumerate(counts):
        for _ in range(count):
            src, dst = random.sample(switches, 2)
            if isinstance(segments, int):
                length = random.randint(1, segments)
            else:
                length = random.choices(range(1, len(segments)+1), weights=segments)[0]
            chain = []
            for _ in range(length):
                kinds = [i for i in range(len(manager.F)) if not chain or i != chain[-1]]
                chain.append(random.choice(kinds))
            bw = random.uniform(*bandwidth)
            cls = deadline_rng.choice(list(PROFILES)) if deadline_profile == 'mixed' else deadline_profile
            multiplier = deadline_rng.uniform(*(delay_ratio or PROFILES[cls]))
            limit = typical_time(length, hops[src][dst]) * multiplier
            req = Request(len(requests), slot, src, dst, chain, bw, limit,
                          holding_time=holding_rng.randint(1, 30))
            req.sla_class = cls
            requests.append(req)
    return requests
