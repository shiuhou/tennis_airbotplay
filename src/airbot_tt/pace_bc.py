"""Actor-only contact imitation; an isolated experiment, not a PACE replacement.

Reuse the pinned PACE ActorCritic. The upstream Distillation class requires a
StudentTeacher policy, so this small offline fit uses PyTorch Adam/MSE directly.
"""
import hashlib
import json
from pathlib import Path
import time

import torch

from airbot_tt.config import ROOT


def recipe():
    return json.loads((ROOT / 'configs/pace_bc.json').read_text())


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bc_source_hashes():
    return {name: sha256(ROOT / name) for name in (
        'configs/pace_bc.json', 'src/airbot_tt/pace_bc.py',
        'scripts/contact_bc.py', 'scripts/train_pace.py',
        'scripts/run_airbot.py', 'tests/pace_bank.py', 'tests/pace_motion.py')}


def trajectory_balanced_loss(prediction, target, trajectory_ids):
    """Each trajectory has equal influence regardless of its duration."""
    error = (prediction - target).square().mean(dim=1)
    return torch.stack([error[trajectory_ids == i].mean()
                        for i in torch.unique(trajectory_ids)]).mean()


def fit_actor(policy, observations, actions, trajectory_ids):
    cfg = recipe()
    if observations.ndim != 2 or actions.ndim != 2 or actions.shape[1] != 6:
        raise ValueError('Expected observation matrix and six requested action labels')
    if len(observations) != len(actions) or trajectory_ids.shape != (len(actions),) or not len(actions):
        raise ValueError('Unpaired or empty demonstration data')
    if not torch.isfinite(observations).all() or not torch.isfinite(actions).all():
        raise ValueError('Non-finite demonstrations')
    if actions.abs().max() > 1 + 1e-7:
        raise ValueError('Contact demonstrations must contain bounded requested actions')
    initial = {k: v.detach().clone() for k, v in policy.state_dict().items()}
    optimizer = torch.optim.Adam(policy.actor.parameters(), lr=cfg['learning_rate'])
    started = time.monotonic()
    history = []
    for update in range(1, cfg['updates'] + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = trajectory_balanced_loss(policy.actor(observations), actions, trajectory_ids)
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite BC loss')
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in policy.actor.parameters()):
            raise RuntimeError('Non-finite BC gradients')
        optimizer.step()
        if update == 1 or update % cfg['log_interval'] == 0:
            history.append(dict(update=update, loss=float(loss.detach())))
        if time.monotonic() - started > cfg['maximum_fit_seconds']:
            raise RuntimeError('Fixed BC fit exceeded wall-time guard; do not extend budget')
    current = policy.state_dict()
    for key, value in current.items():
        if not torch.isfinite(value).all():
            raise RuntimeError('Non-finite BC model')
        if not key.startswith('actor.') and not torch.equal(value, initial[key]):
            raise RuntimeError('BC modified a non-Actor parameter')
    with torch.no_grad():
        error = policy.actor(observations) - actions
        per_trajectory = {str(int(i)): float(error[trajectory_ids == i].square().mean().sqrt())
                          for i in torch.unique(trajectory_ids)}
        joint_rmse = {str(int(i)): error[trajectory_ids == i].square().mean(0).sqrt().cpu().tolist()
                      for i in torch.unique(trajectory_ids)}
        delta = torch.cat([(value - initial[key]).flatten() for key, value in current.items()
                           if key.startswith('actor.')]).norm()
    return dict(history=history, per_trajectory_rmse=per_trajectory,
                per_trajectory_joint_rmse=joint_rmse, actor_update_norm=float(delta),
                final_loss=float(trajectory_balanced_loss(policy.actor(observations), actions, trajectory_ids).detach()),
                optimizer_steps=cfg['updates'], critic_unchanged=True, std_unchanged=True,
                seconds=time.monotonic() - started)


def _refinement_outcomes(evaluation):
    from airbot_tt.pace_serves import FIVE_SERVE_IDS

    episodes = evaluation['episodes']
    if evaluation['total'] != len(FIVE_SERVE_IDS) or tuple(e['raw_id'] for e in episodes) != FIVE_SERVE_IDS:
        raise ValueError('Refinement evaluation must contain each canonical ball in order')
    if any(type(e['hit']) is not bool or not isinstance(e['outcome'], str) or not e['outcome'] for e in episodes):
        raise ValueError('Expected a measured contact flag and terminal outcome per ball')
    return [(e['hit'], e['outcome']) for e in episodes]


def _validate_refinement(directory, manifest, cfg, source_hashes):
    base = recipe()
    fit = manifest['recipe']
    candidate, updates = fit.get('candidate'), fit.get('updates')
    if (not base.keys() <= fit.keys() or type(candidate) is not int or candidate not in (1, 2, 3)
            or type(updates) is not int or not 1 <= updates <= base['updates']):
        raise ValueError('Invalid BC refinement candidate or update budget')
    # Fitting choices may vary across candidates. The evaluation, seed and checkpoint contracts are fixed.
    invariant = ('seeds', 'minimum_contacts_per_seed', 'checkpoint_selection', 'noise_repetitions',
                 'noise_seed', 'noise_std', 'noise_is_diagnostic_only')
    if any(fit[k] != base[k] for k in invariant):
        raise ValueError('Refinement changed the fixed evaluation or checkpoint contract')
    if candidate == 1 and (fit['trajectory_weighting'] != 'equal_ball_then_source_then_trajectory'
                           or fit['optimizer'] != base['optimizer'] or fit['learning_rate'] != base['learning_rate']):
        raise ValueError('First BC refinement requires its declared data-only fit')
    if manifest['cfg'] != cfg or manifest['source_sha256'] != source_hashes or manifest['bc_source_sha256'] != bc_source_hashes():
        raise ValueError('Refinement environment, control or BC source changed')
    sources = manifest['study_source_sha256']
    if 'tests/pace_bc_refine.py' not in sources or any(sha256(ROOT / k) != v for k, v in sources.items()):
        raise ValueError('Refinement study source changed')
    for name, key in [('dataset.pt', 'demonstration_sha256'), ('protocol.json', 'protocol_sha256'),
                      ('results.json', 'evaluation_sha256')]:
        if sha256(directory / name) != manifest[key]:
            raise ValueError(f'Refinement artifact changed: {name}')
    protocol = json.loads((directory / 'protocol.json').read_text())
    if any(protocol[k] != manifest[k] for k in ('cfg', 'recipe', 'source_sha256', 'bc_source_sha256', 'study_source_sha256')):
        raise ValueError('Refinement protocol and initialization disagree')
    inputs = protocol['input_sha256']
    if not inputs or any(sha256(ROOT / k) != v for k, v in inputs.items()):
        raise ValueError('Refinement protocol input changed')
    dataset = (directory / 'dataset.pt').resolve()
    dataset_hash = protocol.get('dataset_sha256')
    if dataset_hash is None:
        dataset_hash = next((v for k, v in inputs.items() if (ROOT / k).resolve() == dataset), None)
    if dataset_hash != manifest['demonstration_sha256']:
        raise ValueError('Refinement protocol does not identify the fitted dataset')
    result = json.loads((directory / 'results.json').read_text())
    if result['status'] != 'PASS' or result['process_exit_code'] != 0 or result['contact_gate'] != 'PASS':
        raise ValueError('Refinement requires a completed passing three-seed evaluation')
    seeds = base['seeds']
    if [r['seed'] for r in result['runs']] != seeds or set(manifest['actors']) != {str(s) for s in seeds}:
        raise ValueError('Refinement must contain the three paired seeds')
    for run in result['runs']:
        seed = run['seed']
        actor = manifest['actors'][str(seed)]
        if actor['path'] != f'actor_{seed}.pt' or run['actor_sha256'] != actor['sha256']:
            raise ValueError('Refinement evaluation must identify the same fitted Actor')
        if run['fitting']['optimizer_steps'] != updates:
            raise ValueError('Refinement evaluation requires the declared last update')
        outcomes = _refinement_outcomes(run['evaluation'])
        if _refinement_outcomes(run['replay_evaluation']) != outcomes:
            raise ValueError('Refinement reload changed a canonical outcome')
        contacts = sum(hit for hit, _ in outcomes)
        if contacts != run['contacts'] or contacts != actor['contacts'] or contacts < base['minimum_contacts_per_seed']:
            raise ValueError('Refinement contact gate failed on the recorded five balls')


def validate_initialization(directory, cfg, source_hashes):
    """Validate the whole three-seed experiment before any PPO trial starts."""
    directory = Path(directory)
    manifest = json.loads((directory / 'initialization.json').read_text())
    refinement = manifest.get('schema') == 'airbot-contact-refinement-v1'
    if not refinement and manifest.get('schema') != 'airbot-contact-bc-v1':
        raise ValueError('Wrong BC initialization schema')
    if manifest.get('status') != 'PASS' or not manifest.get('contact_gate_pass'):
        raise ValueError('All three BC Actors must pass the closed-loop contact gate')
    if refinement:
        _validate_refinement(directory, manifest, cfg, source_hashes)
    else:
        if manifest['recipe'] != recipe() or manifest['cfg'] != cfg:
            raise ValueError('BC recipe or environment/PPO configuration mismatch')
        if manifest['source_sha256'] != source_hashes or manifest['bc_source_sha256'] != bc_source_hashes():
            raise ValueError('BC initialization source changed after validation')
        if manifest['serve_bank_sha256'] != cfg.get('serve_bank_sha256'):
            raise ValueError('BC serve bank mismatch')
        if sha256(directory / 'demonstrations.pt') != manifest['demonstration_sha256']:
            raise ValueError('BC demonstrations changed')
    seeds = recipe()['seeds']
    if set(manifest['actors']) != {str(seed) for seed in seeds}:
        raise ValueError('BC initialization must contain all three paired seeds')
    for seed in seeds:
        row = manifest['actors'][str(seed)]
        if row['contacts'] < recipe()['minimum_contacts_per_seed']:
            raise ValueError('A BC Actor failed the contact gate')
        if sha256(directory / row['path']) != row['sha256']:
            raise ValueError('BC Actor artifact changed')
        if refinement:
            checkpoint = torch.load(directory / row['path'], map_location='cpu', weights_only=True)
            if checkpoint['seed'] != seed or checkpoint.get('protocol_sha256') != manifest['protocol_sha256']:
                raise ValueError('BC Actor was fitted under a different refinement protocol or seed')
        original = Path(manifest['baseline_directory']) / f'A_{seed}' / 'initial.pt'
        if sha256(original) != row['original_initial_sha256']:
            raise ValueError('Original paired initialization changed')
    return manifest


def load_actor_initialization(policy, directory, seed, cfg, source_hashes):
    manifest = validate_initialization(directory, cfg, source_hashes)
    if str(seed) not in manifest['actors']:
        raise ValueError('Unknown BC seed')
    row = manifest['actors'][str(seed)]
    original = torch.load(Path(manifest['baseline_directory']) / f'A_{seed}' / 'initial.pt',
                          map_location='cpu', weights_only=False)
    current = policy.state_dict()
    if original['seed'] != seed or original['cfg'] != cfg or set(current) != set(original['policy']):
        raise ValueError('Original initialization contract mismatch')
    if any(not torch.equal(value.detach().cpu(), original['policy'][key].cpu())
           for key, value in current.items()):
        raise ValueError('Policy is not the exact original seeded initialization')
    artifact = torch.load(Path(directory) / row['path'], map_location='cpu', weights_only=False)
    state = artifact['actor']
    expected = policy.actor.state_dict()
    if artifact['seed'] != seed or set(state) != set(expected):
        raise ValueError('Wrong BC Actor artifact')
    if any(value.shape != expected[key].shape or value.dtype != expected[key].dtype
           or not torch.isfinite(value).all() for key, value in state.items()):
        raise ValueError('Invalid BC Actor parameters')
    # All validation precedes the only policy mutation.
    policy.actor.load_state_dict(state)
    assert all(torch.equal(value.detach().cpu(), original['policy'][key].cpu())
               for key, value in policy.state_dict().items() if not key.startswith('actor.'))
    return dict(schema=manifest['schema'], directory=str(Path(directory).resolve()), seed=seed,
                actor_sha256=row['sha256'], original_initial_sha256=row['original_initial_sha256'],
                demonstration_sha256=manifest['demonstration_sha256'], recipe=manifest['recipe'],
                initialization_sha256=sha256(Path(directory) / 'initialization.json'))


def validate_research_initialization(directory, bank_sha, historical_verification_path=None):
    """Verify the historical candidate2 Actor for an explicitly new experiment.

    This is artifact transfer, not permission to reuse the historical training
    validator or its runtime PASS. The caller must compare ``historical_cfg``
    with its effective cfg and record allowed reward/PPO changes separately.
    Current physics/control/observation compatibility remains the caller's job.
    """
    directory = Path(directory).resolve()
    evidence_dir = ROOT / '.agents/runs/foundation/m7/e_integration'
    evidence_path = (evidence_dir / 'verification.json' if historical_verification_path is None
                     else Path(historical_verification_path).resolve())
    evidence_sha = 'e089164f940eee8b2156bc4a661d91983c06abb0ac75b45e950614d0b1162469'
    if sha256(evidence_path) != evidence_sha:
        raise ValueError('Historical integration verification changed')
    evidence = json.loads(evidence_path.read_text())
    if evidence['status'] != 'PASS' or evidence['schema'] != 'airbot-e-integration-independent-verification-v1':
        raise ValueError('Expected the verified historical integration evidence')
    bound = evidence['input_sha256']
    checked = {}

    def artifact(path):
        path = Path(path).resolve()
        try:
            name = str(path.relative_to(ROOT))
        except ValueError as exc:
            raise ValueError('Research initialization input is outside the recorded workspace') from exc
        expected = bound.get(name)
        if expected is None or sha256(path) != expected:
            raise ValueError('Historical research initialization artifact changed: ' + name)
        checked[name] = expected
        return expected

    initialization_sha = artifact(directory / 'initialization.json')
    manifest = json.loads((directory / 'initialization.json').read_text())
    protocol_sha = artifact(directory / 'protocol.json')
    result_sha = artifact(directory / 'results.json')
    dataset_sha = artifact(directory / 'dataset.pt')
    protocol = json.loads((directory / 'protocol.json').read_text())
    result = json.loads((directory / 'results.json').read_text())
    if (manifest['schema'] != 'airbot-contact-refinement-v1' or manifest['status'] != 'PASS'
            or not manifest['contact_gate_pass'] or manifest['recipe']['candidate'] != 2
            or manifest['serve_bank_sha256'] != bank_sha or manifest['cfg']['serve_bank_sha256'] != bank_sha
            or manifest['protocol_sha256'] != protocol_sha or manifest['evaluation_sha256'] != result_sha
            or manifest['demonstration_sha256'] != dataset_sha or protocol['dataset_sha256'] != dataset_sha):
        raise ValueError('Research Actor artifact/bank/refinement contract differs')
    if any(manifest[key] != protocol[key] for key in
           ('cfg', 'recipe', 'source_sha256', 'bc_source_sha256', 'study_source_sha256')):
        raise ValueError('Research Actor historical protocol differs from initialization')
    bank_path = directory.parents[1] / 'manifest.json'
    if artifact(bank_path) != bank_sha or json.loads(bank_path.read_text()) != manifest['cfg']['serve_bank_manifest']:
        raise ValueError('Research Actor historical serve bank changed')
    preflight_path = evidence_dir / 'cpu_preflight_v2/protocol.json'
    preflight_result_path = evidence_dir / 'cpu_preflight_v2/result.json'
    preflight_sha = artifact(preflight_path)
    artifact(preflight_result_path)
    preflight = json.loads(preflight_path.read_text())
    preflight_result = json.loads(preflight_result_path.read_text())
    if (preflight_result['status'] != 'PASS' or preflight_result['process_exit_code'] != 0
            or preflight_result['protocol_sha256'] != preflight_sha or preflight['cfg'] != manifest['cfg']):
        raise ValueError('Research Actor historical preflight differs')
    mappings = {(row['path'], row['historical_sha256']): row
                for row in preflight['historical_to_current']}
    sources = []
    for field in ('source_sha256', 'bc_source_sha256', 'study_source_sha256'):
        for name, expected in manifest[field].items():
            row = mappings.get((name, expected))
            if row is None or preflight['current_input_sha256'].get(name) != row['current_sha256']:
                raise ValueError('Research Actor historical source mapping is missing: ' + name)
            if row not in sources:
                sources.append(row)
    seeds = manifest['recipe']['seeds']
    if (seeds != [7101, 7102, 7103] or set(manifest['actors']) != {str(seed) for seed in seeds}
            or [row['seed'] for row in result['runs']] != seeds or result['status'] != 'PASS'
            or result['process_exit_code'] != 0 or result['contact_gate'] != 'PASS'
            or result['protocol_sha256'] != protocol_sha):
        raise ValueError('Research Actor requires the complete historical three-seed gate')
    for run in result['runs']:
        seed = run['seed']
        row = manifest['actors'][str(seed)]
        initial_path = Path(manifest['baseline_directory']) / f'A_{seed}/initial.pt'
        if (row['path'] != f'actor_{seed}.pt' or artifact(directory / row['path']) != row['sha256']
                or row['sha256'] != run['actor_sha256']
                or artifact(initial_path) != row['original_initial_sha256']):
            raise ValueError('Research Actor checkpoint or paired initial changed')
        outcomes = _refinement_outcomes(run['evaluation'])
        contacts = sum(hit for hit, _ in outcomes)
        if (outcomes != _refinement_outcomes(run['replay_evaluation'])
                or contacts != row['contacts'] or contacts != run['contacts']
                or contacts < manifest['recipe']['minimum_contacts_per_seed']
                or run['fitting']['optimizer_steps'] != manifest['recipe']['updates']):
            raise ValueError('Research Actor historical contact/reload/last-update contract differs')
    return dict(schema='airbot-research-actor-transfer-v1', directory=str(directory),
                initialization_sha256=initialization_sha, historical_cfg=manifest['cfg'],
                actors=manifest['actors'], bank_sha256=bank_sha,
                historical_verification=dict(path=str(evidence_path), sha256=evidence_sha),
                historical_source_mappings=sources, checked_artifact_sha256=checked,
                scope='Historical Actor identity and gate only; new reward/PPO/current-source experiment is separate')


def load_research_actor(policy, directory, seed, provenance):
    """Load candidate2 actor only, before the caller changes std or warms Critic."""
    if provenance.get('schema') != 'airbot-research-actor-transfer-v1':
        raise ValueError('Expected explicit research Actor-transfer provenance')
    verified = validate_research_initialization(directory, provenance['bank_sha256'],
                                               provenance['historical_verification']['path'])
    if verified != provenance or str(seed) not in verified['actors']:
        raise ValueError('Research Actor-transfer provenance or seed changed')
    directory = Path(directory)
    manifest = json.loads((directory / 'initialization.json').read_text())
    original = torch.load(Path(manifest['baseline_directory']) / f'A_{seed}/initial.pt',
                          map_location='cpu', weights_only=False)
    current = policy.state_dict()
    if (original['seed'] != seed or original['cfg'] != verified['historical_cfg']
            or original['group'] != 'A' or original['actor_dim'] != 115
            or set(current) != set(original['policy'])
            or any(not torch.equal(value.detach().cpu(), original['policy'][key])
                   for key, value in current.items())):
        raise ValueError('Research Actor loading requires the exact original seeded policy, including std=.3')
    artifact = torch.load(directory / verified['actors'][str(seed)]['path'], map_location='cpu', weights_only=True)
    state, expected = artifact['actor'], policy.actor.state_dict()
    if (artifact['seed'] != seed or artifact['protocol_sha256'] != manifest['protocol_sha256']
            or artifact['fitting']['optimizer_steps'] != manifest['recipe']['updates']
            or set(state) != set(expected)
            or any(value.shape != expected[key].shape or value.dtype != expected[key].dtype
                   or not torch.isfinite(value).all() for key, value in state.items())):
        raise ValueError('Invalid research Actor checkpoint')
    policy.actor.load_state_dict(state)
    if any(not torch.equal(value.detach().cpu(), original['policy'][key])
           for key, value in policy.state_dict().items() if not key.startswith('actor.')):
        raise RuntimeError('Research Actor loading changed Critic or std')
    return dict(schema=verified['schema'], seed=seed, initialization_sha256=verified['initialization_sha256'],
                actor_sha256=verified['actors'][str(seed)]['sha256'],
                original_initial_sha256=verified['actors'][str(seed)]['original_initial_sha256'],
                historical_verification=verified['historical_verification'], critic_unchanged=True, std_unchanged=True)


def validate_m74_actor_transfer(spec):
    """Bind the three historical A Actors to their verified synthetic replay.

    This transfers a learned Actor, not the old optimizer or reward contract.
    The original source -> integration replay -> current source mapping is
    explicit. Current reward/environment extensions are recorded separately;
    all other recorded physical/control/config sources must still match.
    """
    if spec.get('schema') != 'airbot-m74-a-actor-transfer-v1':
        raise ValueError('Expected airbot-m74-a-actor-transfer-v1')
    pins = dict(protocol='f753a1ba6f04fc3aa9201f41c2fa111cf1c1666e5837763face6bfbfcceb5b6d',
                integration_verification='e089164f940eee8b2156bc4a661d91983c06abb0ac75b45e950614d0b1162469')
    checked = {}

    def local_path(name):
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT):
            raise ValueError('M74 transfer input must stay in the recorded workspace')
        return path

    def record(key):
        entry = spec[key]
        path = local_path(entry['path'])
        if ((key in pins and entry['sha256'] != pins[key])
                or sha256(path) != entry['sha256']):
            raise ValueError('M74 transfer artifact changed: ' + key)
        checked[str(path.relative_to(ROOT))] = entry['sha256']
        return path, json.loads(path.read_text())

    protocol_path, protocol = record('protocol')
    verification_path, verification = record('integration_verification')
    combined_path, combined = record('combined')
    directory = local_path(spec['directory'])
    seeds = [7101, 7102, 7103]
    if (directory != protocol_path.parent or protocol['mode'] != 'ab'
            or protocol['groups'] != ['A', 'B'] or protocol['seeds'] != seeds
            or protocol['iterations'] != 16 or protocol['num_envs'] != 16
            or protocol['rollout_steps'] != 24 or protocol['transitions_per_trial'] != 6144
            or protocol['cfg']['schema'] != 'airbot-m7-ab-v1'):
        raise ValueError('M74 historical training protocol differs')
    if (verification['schema'] != 'airbot-e-integration-independent-verification-v1'
            or verification['status'] != 'PASS'
            or verification['input_sha256'].get(str(combined_path.relative_to(ROOT))) != spec['combined']['sha256']
            or combined['status'] != 'PASS' or combined['process_exit_code'] != 0
            or combined['reward_group'] != 'D' or not all(combined['checks'].values())):
        raise ValueError('M74 transfer lacks its verified integration replay')
    historical = protocol['source_sha256']
    integrated = combined['source_sha256']
    if not historical.keys() <= integrated.keys():
        raise ValueError('M74 integration source mapping is incomplete')
    extensions = {'src/airbot_tt/pace_env.py', 'src/airbot_tt/pace_guidance.py'}
    mappings = []
    for name, integrated_sha in integrated.items():
        current_sha = sha256(local_path(name))
        if current_sha != integrated_sha and name not in extensions:
            raise ValueError('M74 transfer changes a protected source: ' + name)
        mappings.append(dict(path=name, historical_sha256=historical.get(name),
                             integration_sha256=integrated_sha, current_sha256=current_sha))
    runs = [row for row in combined['runs'] if row['group'] == 'A']
    if ([row['seed'] for row in runs] != seeds
            or set(spec['policy_sha256']) != {str(seed) for seed in seeds}):
        raise ValueError('M74 transfer must retain all three A seeds')
    checkpoints, evaluations = {}, {}
    for row in runs:
        seed = str(row['seed'])
        path = directory / f'A_{seed}/policy.pt'
        digest = sha256(path)
        evaluation = row['evaluation']
        if (digest != row['checkpoint_sha256'] or digest != spec['policy_sha256'][seed]
                or not row['matches_saved'] or evaluation['event_rules'] != 'rally_net_contact_v2'
                or evaluation['total'] != 16 or len(evaluation['episodes']) != 16):
            raise ValueError('M74 Actor or paired replay changed: ' + seed)
        checked[str(path.relative_to(ROOT))] = digest
        checkpoints[seed] = dict(path=str(path), sha256=digest, iteration=16)
        evaluations[seed] = evaluation
    return dict(schema=spec['schema'], directory=str(directory), historical_cfg=protocol['cfg'],
                checkpoints=checkpoints, historical_evaluations=evaluations,
                historical_evaluation_seed=7511, historical_source_sha256=historical,
                integration_source_sha256=integrated, historical_source_mappings=mappings,
                allowed_source_extensions=sorted(extensions), checked_artifact_sha256=checked,
                historical_verification=dict(path=str(verification_path), sha256=spec['integration_verification']['sha256']),
                protocol_sha256=spec['protocol']['sha256'], combined_sha256=spec['combined']['sha256'],
                prior_training_transitions_per_seed=6144,
                scope='Historical A Actor transfer; current R behavior needs its own initial replay')


def load_m74_actor(policy, spec, seed, provenance):
    """Load only the historical A Actor into a caller-created fresh policy.

    The caller owns seeded construction and subsequent noise/critic preparation.
    No historical initial checkpoint, optimizer, Critic or RNG is restored.
    """
    verified = validate_m74_actor_transfer(spec)
    if provenance != verified or str(seed) not in verified['checkpoints']:
        raise ValueError('M74 Actor-transfer provenance or seed changed')
    entry = verified['checkpoints'][str(seed)]
    saved = torch.load(entry['path'], map_location='cpu', weights_only=False)
    current = policy.state_dict()
    if (saved['group'] != 'A' or saved['seed'] != seed or saved['iteration'] != 16
            or saved['cfg'] != verified['historical_cfg']
            or saved['source_sha256'] != verified['historical_source_sha256']
            or set(saved['policy']) != set(current)
            or any(value.shape != current[name].shape or value.dtype != current[name].dtype
                   or not torch.isfinite(value).all() for name, value in saved['policy'].items())):
        raise ValueError('Invalid M74 policy checkpoint or architecture')
    state = {name.removeprefix('actor.'): value for name, value in saved['policy'].items()
             if name.startswith('actor.')}
    protected = {name: value.detach().clone() for name, value in current.items()
                 if not name.startswith('actor.')}
    rng = torch.get_rng_state().clone()
    policy.actor.load_state_dict(state)
    if (any(not torch.equal(value, policy.state_dict()[name]) for name, value in protected.items())
            or not torch.equal(rng, torch.get_rng_state())):
        raise RuntimeError('M74 Actor transfer changed Critic, noise or RNG')
    return dict(schema=verified['schema'], seed=seed, actor_only=True,
                reference_kind='historical_A_actor', checkpoint_path=entry['path'],
                checkpoint_sha256=entry['sha256'], protocol_sha256=verified['protocol_sha256'],
                combined_sha256=verified['combined_sha256'], historical_verification=verified['historical_verification'],
                prior_training_transitions=6144, critic_unchanged=True, std_unchanged=True, rng_unchanged=True)
