"""Frozen CPU traffic: flat real requests in (slot, original index) order."""
import hashlib
import json
from pathlib import Path

import torch
from check_admission import ROOT, generate_traffic

DIRECTORY = ROOT / 'datasets/v1'
VAL = 'val_cogent_hard_r50'
TEST = 'test_cogent_hard_r50'
SPLITS = {
    VAL: ('cogent_dense_hard', 50, 16, 10_000_000),
    TEST: ('cogent_dense_hard', 50, 30, 20_000_000),
    'test_cogent_hard_r30': ('cogent_dense_hard', 30, 20, 21_001_000),
    'test_cogent_hard_r70': ('cogent_dense_hard', 70, 20, 21_002_000),
    'test_cogent_normal_r50': ('cogent_dense_normal', 50, 20, 21_003_000),
    'test_conus_hard_r50': ('conus_dense_hard', 50, 20, 21_004_000),
    'test_nsf_hard_r50': ('nsf_dense_hard', 50, 20, 21_005_000),
}
FIELDS = ('source','dest','length','chain','bandwidth','limit','holding','sla_class')


def train_seed(model_seed, index):
    if model_seed < 0 or not 0 <= index < 100_000:
        raise ValueError('Out of range model seed or episode index')
    return 30_000_000 + 100_000 * model_seed + index


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def trace_hash(trace):
    # Neither seeds nor batch padding identify a request. Ignore unused VNF positions.
    digest = hashlib.sha256()
    for key in ('counts', *FIELDS):
        x = trace[key]
        if key == 'chain':
            x = x.masked_fill(torch.arange(5) >= trace['length'][:,None], 0)
        digest.update(x.contiguous().numpy().tobytes())
    return digest.hexdigest()


def generate(s, rate, seed):
    data = generate_traffic(s, envs=1, slots=50, rate=rate, seed=seed, holding_max=20)
    return dict(seed=seed, counts=data['counts'][0].clone(),
                **{k:data[k][data['valid']] for k in FIELDS})


def pack(traces, device='cpu'):
    counts = torch.stack([t['counts'] for t in traces])
    width = max(1,int(counts.max()))
    valid = torch.arange(width) < counts[...,None]
    result = dict(counts=counts,valid=valid)
    for k in FIELDS:
        flat = torch.cat([t[k] for t in traces])
        buf = flat.new_zeros((*valid.shape,*flat.shape[1:]))
        buf[valid] = flat
        result[k] = buf
    return {key:value.to(device) for key,value in result.items()}


class Frozen:
    def __init__(self, name, role=None):
        path = Path(name)
        if not path.is_file():
            path = DIRECTORY / path.with_suffix('.pt').name
        self.path = path.resolve()
        manifest = json.loads(self.path.with_name('manifest.json').read_text(encoding='utf8'))
        self.entry = manifest['splits'][self.path.stem]
        self.digest = sha(self.path)
        if self.entry['sha256'] != self.digest:
            raise ValueError(f'Trace file checksum mismatch: {path}')
        data = torch.load(self.path,map_location='cpu',weights_only=True)
        self.meta = data['metadata']
        if role and self.meta['role'] != role:
            raise ValueError(f'Expected {role} split, got {path.name}')
        self.topology = ROOT/'env/data'/self.meta['topology']
        if self.meta != self.entry['metadata'] or sha(self.topology) != self.meta['topology_sha256']:
            raise ValueError(f'Incompatible topology or metadata: {path.name}')
        self.traces = data['traces']
        self.seeds = [t['seed'] for t in self.traces]
        self.by_seed = dict(zip(self.seeds,self.traces))
        if (self.seeds != self.entry['seeds'] or len(self.seeds)!=len(self.by_seed)
                or [trace_hash(t) for t in self.traces] != self.entry['trace_sha256']):
            raise ValueError('Inconsistent seeds or trace hashes')

    def batch(self, seeds, device='cpu'):
        return pack([self.by_seed[i] for i in seeds],device)


def bind_split(cfg, parser, training=False):
    """Match CLI flags to one file. Nonstandard smoke runs stay online."""
    name = cfg.dataset
    if not name and training:
        if cfg.slots in (None,50) and cfg.rate in (None,50):
            name = VAL
        else:
            cfg.topology = cfg.topology or 'cogent_dense_hard'
            cfg.slots = 50 if cfg.slots is None else cfg.slots
            cfg.rate = 50 if cfg.rate is None else cfg.rate
            cfg.validation = 2 if cfg.validation is None else cfg.validation
            return None
    # Never infer a test split from topology, rate or seed flags.
    frozen = Frozen(name or VAL)
    if training and frozen.meta['role']!='validation':
        parser.error('Test files cannot be used for training or checkpoint selection')
    if cfg.topology and Path(cfg.topology).stem != frozen.topology.stem:
        parser.error('--topology conflicts with dataset')
    for key in ('slots','rate'):
        if getattr(cfg,key) not in (None,frozen.meta[key]):
            parser.error(f'--{key} conflicts with dataset')
        setattr(cfg,key,frozen.meta[key])
    cfg.topology = frozen.topology.stem
    cfg.dataset = str(frozen.path)
    if training and cfg.validation not in (None,len(frozen.seeds)):
        parser.error('Use the entire v1 validation split')
    cfg.validation = len(frozen.seeds)
    if not training:
        cfg.test_seeds = cfg.test_seeds or frozen.seeds
        if not set(cfg.test_seeds)<=set(frozen.seeds) or len(set(cfg.test_seeds))!=len(cfg.test_seeds):
            parser.error('Use distinct seeds from the selected file')
    return frozen
