"""CPU-only, cached static topology preparation; all runtime arrays are tensors."""
import argparse
import itertools
import json
import random
from pathlib import Path

import networkx as nx
import numpy as np
import torch

SCHEMA = 'sfc_dense_2x_edges_2x_dc_k5_v1'

# Rural is a DC placement, so name the underlying physical graph explicitly.
PRESETS = {'cogent': ('cogent', 'uniform'),
           'conus': ('conus', 'uniform'),
           'nsf': ('nsf', 'rural'),
           'conus_rural': ('conus', 'rural')}


def diverse_paths(graph, source, target, k=5, pool_size=20):
    if source == target:
        return [[source]]  # Exactly one zero-hop route, no duplicate actions.
    # Candidate pool + penalized searches help find routes outside the shortest pool.
    pool = list(itertools.islice(nx.shortest_simple_paths(graph, source, target), pool_size))
    seen = {tuple(p) for p in pool}
    use = {}
    penalty_paths = []
    for _ in range(k):
        p = nx.shortest_path(graph, source, target,
                             weight=lambda u, v, d: 1 + (len(graph)+1)*use.get(frozenset((u,v)), 0))
        penalty_paths.append(p)
        for u, v in zip(p, p[1:]):
            key = frozenset((u,v))
            use[key] = use.get(key, 0)+1
        if tuple(p) not in seen:
            pool.append(p)
            seen.add(tuple(p))
    chosen, used = [], {}
    while pool and len(chosen) < k:
        def score(p):
            edges = [frozenset((u,v)) for u,v in zip(p,p[1:])]
            return (sum(used.get(e,0) for e in edges), len(edges), tuple(p))
        p = min(pool, key=score)
        pool.remove(p)
        chosen.append(p)
        for u,v in zip(p,p[1:]):
            edge = frozenset((u,v))
            used[edge] = used.get(edge,0)+1
    return chosen


def build(seed=0, k=5, pool_size=20, scheme="hard", path_cache=None, *, preset="conus"):
    """Build one preset using the same densification and demand rules as dense Cogent."""
    if scheme not in ("easy", "normal", "hard"):
        raise ValueError("Unknown demand scheme")
    if preset not in PRESETS:
        raise ValueError(f"Unknown topology preset: {preset}")
    from simulation.generator.graph_gen import file_to_graph
    from simulation.generator.test_gen import generate_test

    physical, distribution = PRESETS[preset]
    root = Path(__file__).resolve().parent / 'data' / 'topology'
    node_file = root / f'{physical}_nodes.csv'
    graph = file_to_graph(node_file, root / f'{physical}_edges.txt')
    random.seed(seed)
    np.random.seed(seed)
    manager, _ = generate_test(graph, scheme, distribution, 50, 5, arrival_rate=0)
    net = manager.network.G
    for dc in manager.network.server_nodes:
        for resource in 'crh':
            net.nodes[dc][resource+'_cap'] *= 2

    coordinates = np.loadtxt(node_file, delimiter=',', skiprows=2)
    max_distance = max(d['distance'] for _, _, d in graph.edges(data=True))
    originals = sorted(tuple(sorted(edge)) for edge in net.edges)
    non_edges = nx.non_edges(net)
    # Keep the sampling order of the original dense Cogent builder.
    if physical == 'cogent':
        candidates = sorted(non_edges)
    else:
        candidates = sorted(tuple(sorted(edge)) for edge in non_edges)
    rng = random.Random(seed + 271828)
    extra = rng.sample(candidates, len(originals))
    for u, v in extra:
        distance = float(np.linalg.norm(coordinates[u] - coordinates[v]))
        net.add_edge(u, v, b_cap=rng.uniform(30, 120), b_use=0.0,
                     dl=0.3 * distance / max_distance)
    assert net.number_of_edges() == 2 * len(originals)

    result = tensors_from_manager(manager, k=k, pool_size=pool_size, seed=seed, path_cache=path_cache)
    result['metadata'].update(
        preset=preset, physical_topology=physical, dc_distribution=distribution,
        original_edge_count=len(originals), original_edges=originals, added_edges=sorted(tuple(sorted(edge)) for edge in extra),
        traffic_scheme=scheme, bandwidth_range=[1., 20.] if scheme == 'hard' else [0., 10.],
        calibration_duration=50,
    )
    return result


def tensors_from_manager(manager, k=5, pool_size=20, seed=0, path_cache=None):
    net = manager.network.G
    nodes = sorted(net.nodes)
    mapping = {n:i for i,n in enumerate(nodes)}
    graph = nx.relabel_nodes(net, mapping, copy=True)
    dc = sorted(mapping[x] for x in manager.network.server_nodes)
    switches = sorted(mapping[x] for x in manager.network.switch_nodes)
    edges = sorted(tuple(sorted((u,v))) for u,v in graph.edges)
    edge_id = {edge:i for i,edge in enumerate(edges)}
    n,e,d = len(nodes),len(edges),len(dc)
    if path_cache is None:
        routes = {}
        for u in range(n):
            for v in range(u,n):
                paths = diverse_paths(graph,u,v,k,pool_size)
                routes[u,v] = paths
                routes[v,u] = [list(reversed(p)) for p in paths]
        max_hops = max(len(p)-1 for paths in routes.values() for p in paths)
        max_hops = max(1,max_hops)
        indices = torch.full((n,n,k,max_hops), e, dtype=torch.long)
        exists = torch.zeros(n,n,k,dtype=torch.bool)
        delay = torch.zeros(n,n,k)
        for (u,v), paths in routes.items():
            for option,p in enumerate(paths):
                ids = [edge_id[tuple(sorted((a,b)))] for a,b in zip(p,p[1:])]
                indices[u,v,option,:len(ids)] = torch.tensor(ids,dtype=torch.long)
                exists[u,v,option] = True
                delay[u,v,option] = sum(graph[a][b]['dl'] for a,b in zip(p,p[1:]))
    else:
        # Reuse routes only on the exact same physical network and route config.
        meta = path_cache['metadata']
        assert meta['node_labels'] == nodes and meta['dc_nodes'] == dc
        assert [tuple(x) for x in meta['edges']] == edges
        assert meta['k'] == k and meta['pool_size'] == pool_size and meta['seed'] == seed
        torch.testing.assert_close(path_cache['bandwidth'], torch.tensor([graph[u][v]['b_cap'] for u,v in edges]), rtol=0, atol=0)
        # First selected path for adjacent nodes is the unique one-hop path.
        for u,v in edges:
            assert abs(float(path_cache['path_delay'][u,v,0])-graph[u][v]['dl']) < 1e-6
        indices, exists, delay = (path_cache[key] for key in ('path_indices','path_exists','path_delay'))
        max_hops = indices.shape[-1]
    capacity = torch.tensor([[graph.nodes[x][r+'_cap'] for r in 'crh'] for x in dc],dtype=torch.float32)
    costs = torch.tensor([[graph.nodes[x][r+'_cost'] for r in 'crh'] for x in dc],dtype=torch.float32)
    demands = torch.tensor([[f.cf,f.rf,f.hf] for f in manager.F],dtype=torch.float32)
    processing = torch.tensor([[f.df.get(nodes[x],float('inf'))+graph.nodes[x]['d']
                                for x in dc] for f in manager.F])
    hops = dict(nx.all_pairs_shortest_path_length(graph))
    travel = dict(nx.all_pairs_dijkstra_path_length(graph,weight='dl'))
    hop_matrix = torch.tensor([[hops[u][v] for v in range(n)] for u in range(n)])
    od = {}
    for u in switches:
        for v in switches:
            if u != v:
                od.setdefault(hops[u][v],[]).append((u,v))
    typical = torch.zeros(6,1+int(hop_matrix.max()))
    # Same independent 128-sample calibration definition as request_gen.py.
    for length in range(1,6):
        for distance,pairs in od.items():
            rng = random.Random(f'calibration-v1/{length}/{distance}')
            durations = []
            for _ in range(128):
                node,dst = rng.choice(pairs)
                value = 0.0
                for _ in range(length):
                    vnf = rng.choice(manager.F)
                    candidate = rng.choice(list(vnf.df))
                    target = mapping[candidate]
                    value += travel[node][target]+vnf.df[candidate]+graph.nodes[target]['d']
                    node = target
                durations.append(value+travel[node][dst])
            typical[length,distance] = float(np.median(durations))
    node_feature = torch.zeros(n)
    node_feature[dc] = torch.arange(1,d+1)/d
    node_feature[switches] = -torch.arange(1,len(switches)+1)/len(switches)
    metadata = dict(schema=SCHEMA,seed=seed,nodes=n,dc_count=d,edge_count=e,k=k,
                    max_path_hops=max_hops,diameter=int(hop_matrix.max()),
                    node_labels=nodes,dc_nodes=dc,edges=edges,pool_size=pool_size,
                    path_selection='greedy minimum total shared-edge usage, then hops',
                    reward='next_1_abort_0',holding_max=20)
    return dict(capacity=capacity,costs=costs,demands=demands,processing=processing,
                bandwidth=torch.tensor([graph[u][v]['b_cap'] for u,v in edges],dtype=torch.float32),
                dc_nodes=torch.tensor(dc),switch_nodes=torch.tensor(switches),
                node_feature=node_feature,path_indices=indices,path_exists=exists,
                path_delay=delay,hops=hop_matrix,typical_time=typical,metadata=metadata)


def load(path, device='cpu'):
    data = torch.load(path, map_location='cpu', weights_only=True)
    return {k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in data.items()}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,help='Defaults to data/<preset>_dense_<scheme>.pt')
    p.add_argument('--preset', choices=PRESETS, default='conus')
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--scheme',choices=['easy','normal','hard'],default='hard')
    p.add_argument('--path-cache',type=Path,help='Reuse K paths from an identical physical network')
    p.add_argument('--pool-size',type=int,default=20)
    args = p.parse_args()
    if args.out is None:
        args.out = Path(f'data/{args.preset}_dense_{args.scheme}.pt')
    result = build(args.seed,pool_size=args.pool_size,scheme=args.scheme,
                   path_cache=load(args.path_cache) if args.path_cache else None, preset=args.preset)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    torch.save(result,args.out)
    args.out.with_suffix('.json').write_text(json.dumps(result['metadata'],indent=2))
    meta = result['metadata']
    print(f'{args.out}: {meta["nodes"]} nodes, {meta["dc_count"]} DCs, '
          f'{meta["original_edge_count"]} → {meta["edge_count"]} edges')
