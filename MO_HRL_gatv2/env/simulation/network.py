import networkx as nx


class Network:
    def __init__(self):
        self.G = nx.Graph()

    def add_server_node(self, name, cpu: float, ram: float, hdd: float,
                        cpu_cost: float, ram_cost: float, hdd_cost: float,
                        delay: float):
        self.G.add_node(name, id=self.G.number_of_nodes(), server=True,
                        c_cap=cpu, r_cap=ram, h_cap=hdd,
                        c_use=0.0, r_use=0.0, h_use=0.0,
                        c_cost=cpu_cost, r_cost=ram_cost, h_cost=hdd_cost,
                        d=delay)

    def add_switch_node(self, name):
        self.G.add_node(name, id=self.G.number_of_nodes(), server=False)

    def add_link(self, u, v, bandwidth: float, delay: float):
        self.G.add_edge(u, v,
                        b_cap=bandwidth, b_use=0.0, dl=delay)

    @property
    def server_nodes(self):
        return [node for node in self.G.nodes
                if self.G.nodes[node]['server']]

    @property
    def switch_nodes(self):
        return [node for node in self.G.nodes
                if not self.G.nodes[node]['server']]

    @property
    def c_max(self):
        if 'c_max' not in self.G.graph:
            self.G.graph['c_max'] = max(nx.get_node_attributes(self.G, 'c_cap').values())
        return self.G.graph['c_max']

    @property
    def r_max(self):
        if 'r_max' not in self.G.graph:
            self.G.graph['r_max'] = max(nx.get_node_attributes(self.G, 'r_cap').values())
        return self.G.graph['r_max']

    @property
    def h_max(self):
        if 'h_max' not in self.G.graph:
            self.G.graph['h_max'] = max(nx.get_node_attributes(self.G, 'h_cap').values())
        return self.G.graph['h_max']

    @property
    def b_max(self):
        if 'b_max' not in self.G.graph:
            self.G.graph['b_max'] = max(nx.get_edge_attributes(self.G, 'b_cap').values())
        return self.G.graph['b_max']

    def remaining_cpu(self, node):
        return self.G.nodes[node]['c_cap'] - self.G.nodes[node]['c_use']

    def remaining_ram(self, node):
        return self.G.nodes[node]['r_cap'] - self.G.nodes[node]['r_use']

    def remaining_hdd(self, node):
        return self.G.nodes[node]['h_cap'] - self.G.nodes[node]['h_use']

    def remaining_bandwidth(self, u, v):
        return self.G[u][v]['b_cap'] - self.G[u][v]['b_use']

    def check_network_capacity(self):
        for node in self.server_nodes:
            c = self.remaining_cpu(node)
            r = self.remaining_ram(node)
            h = self.remaining_hdd(node)
            if any(x < -1e-9 for x in (c, r, h)):
                return False

        for u, v in self.G.edges:
            if self.remaining_bandwidth(u, v) < -1e-9:
                return False

        return True

    def reset_usage(self):
        for node in self.server_nodes:
            for res in 'crh':
                self.G.nodes[node][f'{res}_use'] = 0.0
        for u, v in self.G.edges:
            self.G[u][v]['b_use'] = 0.0
