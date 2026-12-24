import os
import random

import networkx as nx


from simulation.generator.graph_gen import file_to_graph
from simulation.generator.network_gen import generate_network, generate_vnf
from simulation.generator.request_gen import generate_requests
from simulation.io import test_export
from simulation.network_manager import Manager


# def reallocate_VNF_resource(manager: Manager, timeline: list, resource: str,
#                             VNF_range: list):
#     solver = pywraplp.Solver.CreateSolver('SCIP')
#     if not solver:
#         return
#
#     infinity = solver.infinity()
#     min_VNF = solver.NumVar(0, infinity, 'cap')
#
#     y = []
#     for i, vnf in enumerate(manager.F):
#         y.append(solver.NumVar(0, infinity, f'y_{i}'))
#         solver.Add(y[i] - min_VNF >= 0)
#         solver.Add(y[i] >= VNF_range[0])
#         solver.Add(y[i] <= VNF_range[1])
#
#     for sfc_list in timeline:
#         constraints = {}
#         for node in manager.network.server_nodes:
#             constraints[node] = solver.Constraint(0, manager.network.G
#                                                   .nodes[node][f'{resource}_cap'])
#         for sfc in sfc_list:
#             for vnf_id, node in zip(sfc.request.Fr, sfc.F_nodes):
#                 constraints[node].SetCoefficient(y[vnf_id], constraints[node]
#                                                  .GetCoefficient(y[vnf_id]) + 1)
#
#     solver.Maximize(min_VNF)
#     status = solver.Solve()
#     assert status == solver.OPTIMAL, 'Impossible reallocation model!'
#
#     for i, vnf in enumerate(manager.F):
#         setattr(vnf, f'{resource}f', random.uniform(0.9, 1) * y[i].solution_value())
#
#
# def reallocate_node_and_VNF_resource(manager: Manager, timeline: list, resource: str,
#                                      VNF_range: list, node_range: list):
#     solver = pywraplp.Solver.CreateSolver('SCIP')
#     if not solver:
#         return
#
#     infinity = solver.infinity()
#     min_VNF = solver.NumVar(0, infinity, 'VNF_cap')
#     max_node = solver.NumVar(0, infinity, 'node_cap')
#
#     y = []
#     z = dict()
#     for i, vnf in enumerate(manager.F):
#         y.append(solver.NumVar(0, infinity, f'y_{i}'))
#         solver.Add(y[i] >= VNF_range[0])
#         solver.Add(y[i] <= VNF_range[1])
#         solver.Add(y[i] - min_VNF >= 0)
#
#     for node in manager.network.server_nodes:
#         z[node] = solver.NumVar(0, infinity, f'z_{node}')
#         solver.Add(z[node] >= node_range[0])
#         solver.Add(z[node] <= node_range[1])
#         solver.Add(z[node] - max_node <= 0)
#
#     for sfc_list in timeline:
#         constraints = {}
#         for node in manager.network.server_nodes:
#             ct = solver.Constraint(-infinity, 0)
#             ct.SetCoefficient(z[node], -1)
#             constraints[node] = ct
#         for sfc in sfc_list:
#             for vnf_id, node in zip(sfc.request.Fr, sfc.F_nodes):
#                 constraints[node].SetCoefficient(y[vnf_id], constraints[node]
#                                                  .GetCoefficient(y[vnf_id]) + 1)
#
#     solver.Maximize(min_VNF / VNF_range[1] - max_node / node_range[1])
#     status = solver.Solve()
#     assert status == solver.OPTIMAL, 'Impossible reallocation model!'
#
#     for i, vnf in enumerate(manager.F):
#         setattr(vnf, f'{resource}f', random.uniform(0.9, 1) * y[i].solution_value())
#     for node in manager.network.server_nodes:
#         manager.network.G.nodes[node][f'{resource}_cap'] \
#             = random.uniform(1, 1.1) * z[node].solution_value()
#
#
# def reallocate_bandwidth(manager: Manager, timeline: list, requests: list, bandwidth_range: list):
#     solver = pywraplp.Solver.CreateSolver('SCIP')
#     if not solver:
#         return
#
#     infinity = solver.infinity()
#     min_req = solver.NumVar(0, infinity, 'bandwidth_cap')
#
#     r = {}
#     for req in requests:
#         r[id(req)] = solver.NumVar(0, infinity, f'r_{id(req)}')
#         solver.Add(r[id(req)] >= bandwidth_range[0])
#         solver.Add(r[id(req)] <= bandwidth_range[1])
#         solver.Add(r[id(req)] - min_req >= 0)
#
#     for sfc_list in timeline:
#         constraints = {}
#         for u, v in manager.network.G.edges:
#             constraints[frozenset([u, v])] = solver.Constraint(0, manager.network.G[u][v]['b_cap'])
#         for sfc in sfc_list:
#             for u, v in zip(sfc.route_nodes[:-1], sfc.route_nodes[1:]):
#                 ct = constraints[frozenset([u, v])]
#                 ct.SetCoefficient(r[id(sfc.request)], ct.GetCoefficient(r[id(sfc.request)] + 1))
#
#     solver.Maximize(min_req)
#     status = solver.Solve()
#     assert status == solver.OPTIMAL, 'Impossible reallocation model!'
#
#     for req in requests:
#         req.br = random.uniform(0.9, 1) * r[id(req)].solution_value()


def generate_test(graph: nx.Graph, scheme: str, server_distribution: str, duration: int, segments: int, arrival_rate=15, deadline_profile="mixed"):
    # network parameters
    cpu_v = ram_v = hdd_v = [20, 50]
    bandwidth_l = [30, 120]
    cpu_cost = [100, 200]
    ram_cost = [50, 100]
    hdd_cost = [10, 30]
    delay_v = [0.1, 0.5]

    network = generate_network(graph, server_distribution,
                               cpu_v, ram_v, hdd_v, bandwidth_l,
                               cpu_cost, ram_cost, hdd_cost, delay_v)

    if type(segments) == int:
        avg_segments = sum(range(1, segments + 1)) / segments
    else:
        avg_segments = sum(p * (seg + 1) for seg, p in enumerate(segments))
    if scheme in ['easy', 'normal']:
        # VNF parameters
        vnf_types = 10
        # cpu_f = ram_f = hdd_f = [2 / duration, 5 / duration]
        delay_f = [0.003 * duration, 0.01 * duration]

        # request parameters
        # segments = (0.5, 0.3, 0.2)
        bandwidth_r = (0, 10)
        delay_ratio = None

        # custom
        servers = len(network.server_nodes)
        limit = min(1.0, servers / 50 / avg_segments)
        if scheme == 'normal':
            limit = min(1.0, 2.0 * servers / 50 / avg_segments)
        cpu_f = ram_f = hdd_f = [1 * limit, 5 * limit]

    elif scheme == 'hard':
        # VNF parameters
        vnf_types = 10
        delay_f = [0.05 * duration, 0.1 * duration]

        # request parameters
        # segments = (0.4, 0.3, 0.2, 0.1)
        bandwidth_r = (1, 20)
        delay_ratio = None

        # custom
        servers = len(network.server_nodes)
        limit = min(1.0, servers / 50 / avg_segments)
        cpu_f = ram_f = hdd_f = [10 * limit, 20 * limit]
    else:
        raise Exception('Scheme not found!')

    # generate
    VNFs = generate_vnf(network, scheme, server_distribution, vnf_types,
                        cpu_f, ram_f, hdd_f, delay_f)
    manager = Manager(network, VNFs)
    # results = generate_requests(scheme, manager, duration, arrival_rate,
    #                             segments, bandwidth_r, delay_ratio, True)
    # if results is None:
    #     return None, None
    # requests, timeline = results

    # # reallocate
    # for resource in ['c', 'r', 'h']:
    #     if resource == 'c':
    #         VNF_range = cpu_f
    #         node_range = cpu_v
    #     elif resource == 'r':
    #         VNF_range = ram_f
    #         node_range = ram_v
    #     elif resource == 'h':
    #         VNF_range = hdd_f
    #         node_range = hdd_v
    #     else:
    #         exit(-1)
    #
    #     if scheme == 'easy':
    #         reallocate_VNF_resource(manager, timeline, resource, VNF_range)
    #     elif scheme == 'normal':
    #         reallocate_node_and_VNF_resource(manager, timeline, resource, VNF_range, node_range)
    #
    # if scheme != 'hard':
    #     reallocate_bandwidth(manager, timeline, requests, (0, 100))
    requests = generate_requests(scheme, manager, duration, arrival_rate,
                                 segments, bandwidth_r, delay_ratio, deadline_profile=deadline_profile)
    if requests is None:
        return None, None
    return manager, requests


if __name__ == '__main__':
    topologies = ['nsf', 'conus', 'cogent']
    server_distributions = ['uniform', 'urban', 'rural', 'centers']
    schemes = ['easy', 'normal', 'hard']
    segments = list(range(1, 4))
    # topologies = ['nsf']
    # server_distributions = ['uniform']
    # schemes = ['easy']
    # segments = [1]

    from pathlib import Path
    data_dir = Path(__file__).resolve().parents[2] / 'data'
    input_path = str(data_dir / 'input_demand15')
    os.makedirs(input_path, exist_ok=True)
    for topology in topologies:
        G = file_to_graph(f'{data_dir}/topology/{topology}_nodes.csv',
                          f'{data_dir}/topology/{topology}_edges.txt')
        for scheme in schemes:
            for seg in segments:
                for dist in server_distributions:
                    out_path = f'{input_path}/{topology}_{dist}_{scheme}_s{seg}.json'
                    if os.path.exists(out_path):
                        continue
                    print('Processing', out_path)
                    manager, requests = generate_test(G, scheme, dist, 50, seg)
                    if manager is None:
                        print('Failed', out_path)
                        continue
                    test_export(out_path, manager, requests)
