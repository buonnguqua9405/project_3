"""Feature layouts and action space dimensions of the batched environment."""

from dataclasses import dataclass


LOCAL_FIELDS = ('source', 'destination', 'current_node',
                *[f'vnf_{i+1}' for i in range(5)],
                *[f'placement_{i+1}' for i in range(5)],
                'bandwidth', 'holding_time', 'delay_limit', 'delay_so_far',
                'delay_slack', 'stage', 'complete', 'next_vnf',
                'next_cpu', 'next_ram', 'next_hdd')
WORKLOAD_FIELDS = ('slot', 'pending_fraction', 'resolved_slot_fraction',
                   'accepted_slot_fraction', 'arrivals_so_far_scaled',
                   'resolved_fraction', 'accepted_fraction',
                   'pending_bandwidth_scaled', 'pending_mean_length',
                   'pending_mean_holding')


@dataclass(frozen=True)
class ModelConfig:
    dc_count: int = 31
    edge_count: int = 232
    paths: int = 5
    hidden: int = 256

    @property
    def context_dim(self):
        return 3 * self.dc_count + self.edge_count + len(WORKLOAD_FIELDS)

    @property
    def observation_dim(self):
        return self.context_dim + len(LOCAL_FIELDS)

    @property
    def action_count(self):
        return (self.dc_count + 1) * self.paths + 1
