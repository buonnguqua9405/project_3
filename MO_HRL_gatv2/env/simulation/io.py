import json
from typing import List

from simulation.network import Network
from simulation.network_manager import Manager, VNF
from simulation.requests import Request


def test_export(file_path: str, manager: Manager, requests: List[Request]):
    data = {'schema': 'nfv_holding_v1',
            'units': {'arrival': 'slot', 'holding_time': 'slot',
                      'delay': 'latency_unit',
                      'unit_cost': 'currency_per_resource_unit_per_slot',
                      'total_cost': 'currency'},
            'V': {}, 'E': [], 'F': [], 'R': []}

    # network info
    G = manager.network.G
    for node in G.nodes:
        if G.nodes[node]['server']:
            node_data = {
                'server': True,
                'c_v': G.nodes[node]['c_cap'],
                'r_v': G.nodes[node]['r_cap'],
                'h_v': G.nodes[node]['h_cap'],
                'd_v': G.nodes[node]['d'],
                'cost_c': G.nodes[node]['c_cost'],
                'cost_r': G.nodes[node]['r_cost'],
                'cost_h': G.nodes[node]['h_cost'],
            }
        else:
            node_data = {
                'server': False,
            }
        data['V'][node] = node_data

    for u, v, attrs in G.edges.data():
        link_data = {
            'u': u,
            'v': v,
            'b_l': attrs['b_cap'],
            'd_l': attrs['dl']
        }
        data['E'].append(link_data)

    # VNF info
    for vnf in manager.F:
        vnf_data = {
            'c_f': vnf.cf,
            'r_f': vnf.rf,
            'h_f': vnf.hf,
            'd_f': vnf.df
        }
        data['F'].append(vnf_data)

    # request info
    for req in requests:
        req_data = {
            'T': req.arrival,
            'st_r': int(req.st),
            'd_r': int(req.d),
            'F_r': req.Fr,
            'b_r': req.br,
            'd_max': req.dr,
            'holding_time': req.holding_time
        }
        if hasattr(req, 'sla_class'):
            req_data['sla_class'] = req.sla_class
        data['R'].append(req_data)

    with open(file_path, 'w') as f:
        json.dump(data, f, indent=4)


def test_import(file_path: str, lifetime=-1, *, load_requests=True):
    with open(file_path) as f:
        data = json.load(f)

        network = Network()
        for node, node_info in data['V'].items():
            node = int(node)
            if not node_info['server']:
                network.add_switch_node(node)
            else:
                network.add_server_node(node,
                                        node_info['c_v'], node_info['r_v'], node_info['h_v'],
                                        node_info['cost_c'], node_info['cost_r'], node_info['cost_h'],
                                        node_info['d_v'])
        for edge in data['E']:
            network.add_link(edge['u'], edge['v'], edge['b_l'], edge['d_l'])

        VNFs = []
        for vnf_info in data['F']:
            delay = {int(k): v for k, v in vnf_info['d_f'].items()}
            vnf = VNF(vnf_info['c_f'], vnf_info['r_f'], vnf_info['h_f'], delay)
            VNFs.append(vnf)

        manager = Manager(network, VNFs)

        requests = []
        for idx, req_info in enumerate(data['R'] if load_requests else []):
            if 'holding_time' not in req_info:
                raise ValueError('Legacy case has no holding_time. Regenerate with make_case.py; '
                                 'delay_max cannot be used as session duration.')
            req = Request(idx, req_info['T'], req_info['st_r'], req_info['d_r'],
                          req_info['F_r'], req_info['b_r'], req_info['d_max'],
                          holding_time=req_info['holding_time'])
            if 'sla_class' in req_info:
                req.sla_class = req_info['sla_class']
            if lifetime < 0 or req.arrival < lifetime:
                requests.append(req)

        return manager, requests


if __name__ == '__main__':
    test_import('../data/input/nsf_rural_easy.json')
