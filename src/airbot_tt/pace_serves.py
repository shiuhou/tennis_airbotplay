"""Verified DeepMind training states and independent episode sampling.

The fixed-five diagnostic and the broader dynamic curriculum have separate
contracts. Neither is held-out data or a reachability certificate. Original
spin is retained; simulation deliberately starts with zero spin.
"""
import hashlib
import json
import math
from pathlib import Path
import statistics

import numpy as np

from .config import ROOT

FIVE_SERVE_IDS = (9378, 10818, 5255, 12250, 14852)
SOURCE_COMMIT = '54cf18e41a8f134d98ad38710001ed50aabb8ebc'
AUDIT_DIR = ROOT / '.agents/runs/foundation/deepmind_audit'
SCHEMA = 'deepmind-five-train-serves-v1'
FIELDS = ('pos_x', 'pos_y', 'pos_z', 'vel_x', 'vel_y', 'vel_z',
          'w_vel_x', 'w_vel_y', 'w_vel_z')


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _official_rows(audit_dir, raw_ids):
    """Read selected identities from the pinned, unmodified official files."""
    audit_dir = Path(audit_dir)
    source = json.loads((ROOT / 'configs/deepmind_sources.json').read_text())
    if source['commit'] != SOURCE_COMMIT:
        raise ValueError('The five-serve experiment requires the audited source commit')
    hashes = {'configs/deepmind_sources.json': _sha(ROOT / 'configs/deepmind_sources.json')}
    official = {}
    for filename in ('serves.json', 'rallies.json'):
        item = next(x for x in source['files'] if x['path'] == filename)
        path = audit_dir / 'source' / filename
        if _sha(path) != item['sha256']:
            raise ValueError('Official DeepMind bytes differ: ' + filename)
        hashes[filename] = item['sha256']
        for row in json.loads(path.read_text()):
            if row['id'] in raw_ids:
                if row['id'] in official:
                    raise ValueError('Duplicate official row identity')
                official[row['id']] = (filename.removesuffix('.json'), row)
    if set(official) != set(raw_ids):
        raise ValueError('Missing pinned source row')
    return official, hashes


def _transform_source(raw):
    original = np.array([raw[field] for field in FIELDS], dtype=float)
    if not np.isfinite(original).all() or original[1] * original[4] >= 0:
        raise ValueError('Invalid source state')
    sign = 1 if original[1] > 0 else -1
    rotation = np.array([[0, sign, 0], [-sign, 0, 0], [0, 0, 1]])
    state = np.r_[rotation @ original[:3] + [0, 0, .76], rotation @ original[3:6]]
    return original, state, rotation @ original[6:]


def _verified_rows(audit_dir):
    """Rebuild the five states; their frozen split/contact evidence is required."""
    audit_dir = Path(audit_dir)
    official, hashes = _official_rows(audit_dir, FIVE_SERVE_IDS)
    contacts_path = audit_dir / 'contact_cases.json'
    contacts = json.loads(contacts_path.read_text())
    if contacts['source_commit'] != SOURCE_COMMIT:
        raise ValueError('Contact evidence source differs')
    selected = [r for r in contacts['rows'] if r['id'] in FIVE_SERVE_IDS]
    if len(selected) != len(FIVE_SERVE_IDS) or len({r['id'] for r in selected}) != len(FIVE_SERVE_IDS):
        raise ValueError('Missing or duplicate audited train contacts')
    audited = {r['id']: r for r in selected}
    hashes['contact_cases.json'] = _sha(contacts_path)
    rows = []
    for raw_id in FIVE_SERVE_IDS:
        if raw_id not in official:
            raise ValueError('Missing pinned source row')
        kind, raw = official[raw_id]
        original, state, omega = _transform_source(raw)
        evidence = audited[raw_id]
        if evidence['split'] != 'train' or not evidence.get('low_spin') or np.linalg.norm(omega) > 10:
            raise ValueError('Selected row is not an audited low-spin train contact')
        # Frozen raw-ID split from the existing audit, independently recomputed.
        bucket = int.from_bytes(hashlib.sha256(f'8121:{raw_id}'.encode()).digest()[:8], 'big') / 2**64
        if bucket >= .6:
            raise ValueError('Selected identity is outside the frozen train split')
        if (not np.array_equal(state, np.array(evidence['state']))
                or not np.array_equal(omega, np.array(evidence['omega']))
                or not np.array_equal(original, np.array(evidence['source_state']))):
            raise ValueError('Audited transform differs from pinned original state')
        rows.append(dict(id=raw_id, kind=kind, split='train', source_state=original.tolist(),
                         state=state.tolist(), omega=omega.tolist(), simulated_omega=[0., 0., 0.]))
    return rows, hashes


def prepare_five_serve_bank(destination, audit_dir=AUDIT_DIR):
    """Write a small deterministic manifest; identical existing manifests are verified."""
    destination = Path(destination)
    rows, hashes = _verified_rows(audit_dir)
    manifest = dict(schema=SCHEMA, source_commit=SOURCE_COMMIT, source_license='CC-BY-4.0',
                    attribution='Google LLC, Competitive Robot Table Tennis: Initial Ball States (2025)',
                    audit_directory=str(Path(audit_dir).resolve()), source_sha256=hashes,
                    scope='Five inspected train contacts, no perturbations; not heldout or certified return data',
                    spin_approximation='Original omega retained; simulated angular velocity is zero',
                    rows=rows)
    if destination.exists():
        if json.loads(destination.read_text()) != manifest:
            raise FileExistsError('Existing serve bank differs; it will not be overwritten')
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(manifest, indent=2) + '\n')
    FixedServeBank(destination)
    return destination


class FixedServeBank:
    """Validated immutable states for the predeclared five-serve experiment."""

    def __init__(self, path):
        path = Path(path)
        self.manifest = json.loads(path.read_text())
        manifest = self.manifest
        if manifest.get('schema') != SCHEMA or manifest.get('source_commit') != SOURCE_COMMIT:
            raise ValueError('Unsupported serve-bank contract')
        rows = manifest.get('rows', [])
        if tuple(r.get('id') for r in rows) != FIVE_SERVE_IDS:
            raise ValueError('Expected exactly the five ordered training identities')
        states = np.asarray([r.get('state') for r in rows], dtype=float)
        if states.shape != (5, 6) or not np.isfinite(states).all():
            raise ValueError('Serve states must be finite 5 by 6 SI values')
        if any(r.get('split') != 'train' or r.get('simulated_omega') != [0., 0., 0.] for r in rows):
            raise ValueError('Only zero-spin approximations of train rows are allowed')
        # Verify official source and transform on every load, before opening a simulator.
        expected, hashes = _verified_rows(manifest.get('audit_directory', AUDIT_DIR))
        if rows != expected or manifest.get('source_sha256') != hashes:
            raise ValueError('Serve bank no longer matches audited source states/hashes')
        self.rows = rows
        self.states = states
        self.states.setflags(write=False)
        self.sha256 = _sha(path)


class DynamicServeBank:
    """The complete original train cohort, with an explicit curriculum stage.

    Rebuild raw states/splits and the slow-half selection without using policy
    outcomes. Cached bounce geometry defines four sampling cells; it is not
    evidence that a ball is reachable. The same manifest hash covers both
    stages, so callers must also persist ``stage_name`` in their protocol.
    """

    cell_names = ('left_negative_vy', 'left_nonnegative_vy',
                  'nonnegative_y_negative_vy', 'nonnegative_y_nonnegative_vy')

    def __init__(self, path, stage='slow101'):
        path = Path(path)
        manifest = json.loads(path.read_text())
        source = manifest.get('source', {})
        if (manifest.get('schema') != 'airbot-dynamic-course-v1'
                or source.get('commit') != SOURCE_COMMIT
                or source.get('path_base') != 'repository_root'
                or stage not in ('slow101', 'full201')):
            raise ValueError('Unsupported dynamic serve-bank contract or stage')
        inputs = source.get('input_sha256', {})
        prefix = '.agents/runs/foundation/deepmind_audit/'
        required = {'configs/deepmind_audit.json', 'configs/deepmind_sources.json'} | {
            prefix + name for name in ('source/manifest.json', 'source/serves.json',
                'source/rallies.json', 'forecasts.json', 'transformed.json', 'summary.json')}
        if not required.issubset(inputs):
            raise ValueError('Dynamic source provenance is incomplete')
        for name, digest in inputs.items():
            relative = Path(name)
            if relative.is_absolute() or '..' in relative.parts or _sha(ROOT / relative) != digest:
                raise ValueError('Dynamic source hash differs: ' + name)
        audit_cfg = json.loads((ROOT / 'configs/deepmind_audit.json').read_text())
        summary = json.loads((AUDIT_DIR / 'summary.json').read_text())
        if (audit_cfg['commit'] != SOURCE_COMMIT or audit_cfg['split_seed'] != 8121
                or audit_cfg['split_ratio'] != [.6, .2, .2]
                or audit_cfg['low_spin_norm_max_rad_s'] != 10.
                or summary['config_sha256'] != inputs['configs/deepmind_audit.json']):
            raise ValueError('Dynamic course changed the original audit/split contract')
        forecasts = json.loads((AUDIT_DIR / 'forecasts.json').read_text())
        eligible = sorted((r for r in forecasts if r.get('low_spin') and r.get('own_bounce')
                           and r.get('current_task_bounds')), key=lambda r: r['id'])
        eligible_ids = [r['id'] for r in eligible]
        if len(eligible_ids) != 343 or len(set(eligible_ids)) != 343:
            raise ValueError('Expected the original 343 eligible identities')
        official, _ = _official_rows(AUDIT_DIR, set(eligible_ids))
        splits = {name: [] for name in ('train', 'validation', 'test')}
        transformed = {}
        for forecast in eligible:
            raw_id = forecast['id']
            original, state, omega = _transform_source(official[raw_id][1])
            bucket = int.from_bytes(hashlib.sha256(f'8121:{raw_id}'.encode()).digest()[:8], 'big') / 2**64
            split = 'train' if bucket < .6 else ('validation' if bucket < .8 else 'test')
            if forecast['split'] != split or np.linalg.norm(omega) > 10.:
                raise ValueError('Dynamic identity is outside its original low-spin split')
            splits[split].append(raw_id)
            transformed[raw_id] = (original, state, omega, forecast)

        def ids_hash(ids):
            return hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()

        for name, expected_count in (('train', 201), ('validation', 69), ('test', 73)):
            recorded = source['eligible_splits'][name]
            if (len(splits[name]) != expected_count or recorded['count'] != expected_count
                    or recorded['raw_ids'] != splits[name]
                    or recorded['raw_ids_sha256'] != ids_hash(splits[name])
                    or recorded['training_allowed'] != (name == 'train')):
                raise ValueError('Dynamic course changed the original cohort or split')
        rows = manifest.get('rows', [])
        if [r.get('id') for r in rows] != splits['train']:
            raise ValueError('Dynamic rows must contain all 201 original train IDs exactly once')
        speeds, cells = {}, {}
        for row in rows:
            raw_id = row['id']
            original, state, omega, forecast = transformed[raw_id]
            speed = math.sqrt(sum(float(x) * float(x) for x in state[3:]))
            cell = self.cell_names[(0 if forecast['bounce']['position_m'][1] < 0 else 2)
                                   + (0 if state[4] < 0 else 1)]
            if (row['kind'] != official[raw_id][0] or row['split'] != 'train'
                    or row['source_state'] != original.tolist() or row['state'] != state.tolist()
                    or row['omega'] != omega.tolist() or row['simulated_omega'] != [0., 0., 0.]
                    # Python versions can round sum() differently by one ULP.
                    # Raw states and stage membership are still checked exactly.
                    or not math.isclose(row['initial_speed_m_s'], speed, rel_tol=1e-15)
                    or row['cell'] != cell
                    or row['initial_heading_deg'] != math.degrees(math.atan2(state[4], -state[3]))
                    or row['predicted_own_bounce'] != {k: forecast['bounce'][k] for k in ('time_s', 'position_m')}):
                raise ValueError('Dynamic row differs from its original state/bounce geometry')
            speeds[raw_id], cells[raw_id] = speed, cell
        cutoff = statistics.median(speeds.values())
        slow = [raw_id for raw_id in splits['train'] if speeds[raw_id] <= cutoff]
        selection = manifest['selection']
        if (len(slow) != 101
                or not math.isclose(selection['original_train_speed_median_m_s'], cutoff, rel_tol=1e-15)
                or selection['parent_train_count'] != 201 or selection['slow_count'] != 101):
            raise ValueError('Dynamic slow stage must use the unrounded original train median')
        stages = manifest.get('stages', [])
        if [item.get('id') for item in stages] != ['slow101', 'full201']:
            raise ValueError('Expected both ordered dynamic curriculum stages')
        weights = {}
        for spec, ids in zip(stages, (slow, splits['train'])):
            if (spec['raw_ids'] != ids or spec['count'] != len(ids)
                    or spec['raw_ids_sha256'] != ids_hash(ids)
                    or [c.get('id') for c in spec['cells']] != list(self.cell_names)):
                raise ValueError('Dynamic stage membership differs from the original train selection')
            probabilities = {}
            for item in spec['cells']:
                members = [raw_id for raw_id in ids if cells[raw_id] == item['id']]
                if (not members or item['raw_ids'] != members or item['count'] != len(members)
                        or item['cell_probability'] != .25
                        or item['within_cell_probability'] != 1 / len(members)
                        or item['per_id_probability'] != 1 / (4 * len(members))):
                    raise ValueError('Dynamic sampling requires four equal cells, uniform within each')
                probabilities.update({raw_id: 1 / (4 * len(members)) for raw_id in members})
            if any(r['sampling_probability'].get(spec['id']) != probabilities.get(r['id'], 0.) for r in rows):
                raise ValueError('Dynamic row sampling probability differs from its cell')
            evaluation = spec['evaluation']
            if (evaluation['raw_ids'] != ids or evaluation['episodes_per_id'] != 1
                    or evaluation['denominator_per_policy'] != len(ids) or not evaluation['include_all_failures']):
                raise ValueError('Dynamic evaluation must retain every declared raw ID exactly once')
            weights[spec['id']] = probabilities
        selected = slow if stage == 'slow101' else splits['train']
        by_id = {r['id']: r for r in rows}
        self.manifest, self.stage_name = manifest, stage
        self.rows = [by_id[raw_id] for raw_id in selected]
        self.states = np.asarray([r['state'] for r in self.rows], dtype=float)
        self.weights = np.asarray([weights[stage][raw_id] for raw_id in selected], dtype=float)
        self.cell_indices = tuple(np.asarray([i for i, r in enumerate(self.rows) if r['cell'] == name], dtype=np.int64)
                                  for name in self.cell_names)
        for value in (self.states, self.weights, *self.cell_indices):
            value.setflags(write=False)
        self.sha256 = _sha(path)

    def make_cycles(self, num_envs, seed):
        """Adapt the existing next(env_id) interface; draws are with replacement."""
        return GroupedServeSampler(self.cell_indices, num_envs, seed)


class GroupedServeSampler:
    """Independent per-env draws: four equal cells, then a uniform row."""

    def __init__(self, cell_indices, num_envs, seed):
        if num_envs <= 0 or len(cell_indices) != 4 or any(len(c) == 0 for c in cell_indices):
            raise ValueError('Four nonempty cells and a positive environment count are required')
        self.cell_indices, self.num_envs = cell_indices, num_envs
        self.reseed(seed)

    def reseed(self, seed):
        self.rng = [np.random.default_rng(np.random.SeedSequence([seed, 0x44594331, i]))
                    for i in range(self.num_envs)]

    def next(self, env_id):
        if not 0 <= env_id < self.num_envs:
            raise IndexError('Unknown environment')
        rng = self.rng[env_id]
        cell = self.cell_indices[int(rng.integers(4))]
        return int(cell[int(rng.integers(len(cell)))])


class ShuffledServeCycles:
    """Each environment sees every row once per shuffled cycle, independent of others."""

    def __init__(self, bank_size, num_envs, seed):
        if bank_size <= 0 or num_envs <= 0:
            raise ValueError('Positive bank/environment sizes required')
        self.bank_size = bank_size
        self.num_envs = num_envs
        self.reseed(seed)

    def reseed(self, seed):
        self.rng = [np.random.default_rng(np.random.SeedSequence([seed, i])) for i in range(self.num_envs)]
        self.pending = [[] for _ in range(self.num_envs)]

    def next(self, env_id):
        if not 0 <= env_id < self.num_envs:
            raise IndexError('Unknown environment')
        if not self.pending[env_id]:
            self.pending[env_id] = self.rng[env_id].permutation(self.bank_size).tolist()
        return self.pending[env_id].pop()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='Local experiment manifest path')
    args = parser.parse_args()
    destination = prepare_five_serve_bank(args.output)
    print('FIVE_SERVE_BANK', destination, FixedServeBank(destination).sha256)
