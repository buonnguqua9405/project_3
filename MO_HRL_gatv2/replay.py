"""Bounded CPU replay. Trace links reference immutable decisions, never future episodes."""
from collections import deque
from dataclasses import dataclass
import random

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence


def subset(data, indices):
    return {k: x[indices] for k, x in data.items()}


def freeze(data):
    # A copy per row avoids pinning an entire collection batch for one live record.
    arrays = {k: v.detach().cpu().numpy() for k,v in data.items()}
    return [{k: np.array(x[i], copy=True) for k,x in arrays.items()}
            for i in range(len(next(iter(arrays.values()))))]


def batch_dict(records, device, high=True):
    fixed = {'free', 'bw', 'cal', 'workload'}
    result = {}
    for k in records[0]:
        parts = [x[k] for x in records]
        if high and k not in fixed:
            result[k] = pad_sequence([torch.from_numpy(x) for x in parts], batch_first=True).to(device)
        else:
            result[k] = torch.from_numpy(np.stack(parts)).to(device)
    return result


@dataclass(slots=True)
class Event:
    high: dict
    low: dict | None
    action: int  # -1 encodes STOP independently of W
    slot: int
    greedy: bool
    source: str
    version: int
    reward: float = 0.
    traffic_seed: int | None = None

    @property
    def is_high(self):
        return self.low is None


@dataclass(slots=True)
class Trace:
    events: tuple
    end: Event | None
    horizon: int
    outcome: float  # warm-up MC target even when a later decision was exploratory
    reason: str

    def returns(self, gamma=1., baseline=25., scale=50.):
        """Discount by elapsed slots, including empty slots and the last slot."""
        first = self.events[0].slot
        delta = (self.horizon if self.end is None else self.end.slot) - first
        reward = sum(x.reward * gamma ** (x.slot-first) for x in self.events)
        discount = gamma ** delta
        elapsed = delta if gamma == 1. else (1.-discount)/(1.-gamma)
        return (reward-baseline*elapsed)/scale, discount if self.end is not None else 0.


class Ring:
    def __init__(self, capacity):
        self.data = []
        self.capacity = capacity
        self.position = 0

    def append(self, x):
        if len(self.data) < self.capacity:
            self.data.append(x)
        else:
            self.data[self.position] = x
        self.position = (self.position+1) % self.capacity

    def __len__(self):
        return len(self.data)

    def sample(self, n):
        return random.sample(self.data, n)


class Replay:
    def __init__(self, high_size=50000, low_size=200000):
        self.high = Ring(high_size)
        self.low = Ring(low_size)


class Trajectory:
    """One row. A request is one H1 decision followed by zero or more L1 actions."""
    def __init__(self, replay, slots):
        self.replay = replay
        self.slots = slots
        self.pending = deque()
        self.current = []

    def record(self, event):
        if event.is_high:
            self.close_request(event)
        self.current.append(event)

    def resolve(self, reward):
        if self.current:
            self.current[-1].reward = float(reward)

    def emit(self, decisions, next_h, reason):
        start = decisions[0]
        outcome = self.current[-1].reward if not start.is_high else 0.
        for index, step in enumerate(decisions[1:],1):
            if not step.greedy:
                next_h, decisions, reason = step, decisions[:index], 'non_greedy'
                break
        buffer = self.replay.high if start.is_high else self.replay.low
        buffer.append(Trace(tuple(decisions),next_h,self.slots,outcome,reason))

    def close_request(self, next_h):
        if not self.current:
            return
        for offset in range(1,len(self.current)):
            self.emit(self.current[offset:],next_h,'request' if next_h else 'terminal')
        self.pending.append(self.current)
        self.current = []
        if len(self.pending) == 16 or next_h is None:
            while self.pending:
                self.emit([x for request in self.pending for x in request], next_h,
                          'horizon' if next_h else 'terminal')
                self.pending.popleft()
                if next_h is not None:
                    break

    def finish(self):
        self.close_request(None)
        assert not self.pending
