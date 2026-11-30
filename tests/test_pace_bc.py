"""Actor-only contact initialization, balanced supervision and artifact guards."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from airbot_tt.pace_bc import (
    bc_source_hashes, fit_actor, load_actor_initialization, recipe,
    trajectory_balanced_loss, validate_initialization,
    validate_research_initialization, load_research_actor,
    validate_m74_actor_transfer, load_m74_actor,
)


class SmallPolicy(nn.Module):
    """Use the same actor/critic/std ownership as the pinned ActorCritic."""

    def __init__(self):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(115, 8), nn.ELU(), nn.Linear(8, 6))
        self.critic = nn.Sequential(nn.Linear(200, 8), nn.ELU(), nn.Linear(8, 1))
        self.std = nn.Parameter(torch.full((6,), .3))


def snapshot(module):
    return {key: value.detach().clone() for key, value in module.state_dict().items()}


class ContactBCTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_longer_trajectory_does_not_outvote_shorter_trajectory(self):
        prediction = torch.tensor([[1.] * 6] * 3 + [[3.] * 6], requires_grad=True)
        target = torch.zeros_like(prediction)
        ids = torch.tensor([9378, 9378, 9378, 10818])
        loss = trajectory_balanced_loss(prediction, target, ids)
        self.assertAlmostEqual(float(loss), 5.)
        # Duplicating the longer trajectory must not change the relative weight.
        expanded = torch.tensor([0, 1, 2, 0, 1, 2, 3])
        duplicated = trajectory_balanced_loss(prediction[expanded], target[expanded], ids[expanded])
        self.assertTrue(torch.equal(loss, duplicated))
        loss.backward()
        self.assertTrue(torch.isfinite(prediction.grad).all())
        self.assertGreater(float(prediction.grad[-1].sum()), float(prediction.grad[:3].sum()))

    def test_real_bc_fit_updates_actor_without_training_critic_or_noise(self):
        torch.manual_seed(7101)
        policy = SmallPolicy()
        observations = torch.randn(10, 115)
        targets = .2 * torch.tanh(observations[:, :6])
        ids = torch.tensor([9378, 10818, 5255, 12250, 14852] * 2)
        before = snapshot(policy)
        inputs_before = observations.clone(), targets.clone(), ids.clone()
        initial_loss = float(trajectory_balanced_loss(policy.actor(observations), targets, ids))
        result = fit_actor(policy, observations, targets, ids)
        final_loss = float(trajectory_balanced_loss(policy.actor(observations), targets, ids))
        self.assertLess(final_loss, initial_loss * .1)
        self.assertEqual(result['optimizer_steps'], 2000)
        self.assertGreater(result['actor_update_norm'], 0.)
        self.assertTrue(result['critic_unchanged'])
        self.assertTrue(result['std_unchanged'])
        self.assertTrue(any(not torch.equal(value, before[key])
                            for key, value in policy.state_dict().items() if key.startswith('actor.')))
        for key, value in policy.state_dict().items():
            if not key.startswith('actor.'):
                self.assertTrue(torch.equal(value, before[key]), key)
        self.assertTrue(all(parameter.grad is None for parameter in policy.critic.parameters()))
        self.assertIsNone(policy.std.grad)
        for actual, original in zip((observations, targets, ids), inputs_before):
            self.assertTrue(torch.equal(actual, original))

    def test_invalid_demonstrations_cannot_partially_train_actor(self):
        policy = SmallPolicy()
        observations = torch.zeros(5, 115)
        ids = torch.arange(5)
        before = snapshot(policy)
        for bad_value in (float('nan'), 1.1):
            actions = torch.zeros(5, 6)
            actions[0, 0] = bad_value
            with self.subTest(bad_value=bad_value), self.assertRaises(ValueError):
                fit_actor(policy, observations, actions, ids)
            self.assertTrue(all(torch.equal(value, before[key])
                                for key, value in policy.state_dict().items()))

    def test_demonstrations_copy_pre_action_inputs_and_exclude_reset_and_padding(self):
        path = Path(__file__).resolve().parents[1] / 'scripts/contact_bc.py'
        spec = importlib.util.spec_from_file_location('contact_bc_unit_subject', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        env = SimpleNamespace(n=7, serve_id=torch.ones(7, dtype=torch.long), elapsed=torch.zeros(7),
                              events=SimpleNamespace(phase=torch.zeros(7, dtype=torch.long)),
                              tensor=lambda array: torch.tensor(array, dtype=torch.float32))
        scripts = [np.full((2, 6), .1 * i, dtype=np.float32) for i in range(5)]
        recorder = module.Demonstrations(env, scripts)
        obs = torch.arange(7 * 115, dtype=torch.float32).reshape(7, 115)
        original_obs = obs.clone()
        action = recorder.act_inference(obs)
        self.assertEqual(action.shape, (7, 6))
        # Mutate the caller-owned buffers as a simulator step would do.
        obs.add_(1000)
        action.fill_(999)
        env.serve_id[0] += 1
        env.elapsed += 1 / 48
        env.events.phase += 1
        next_action = recorder.act_inference(obs)
        obs.zero_()
        next_action.fill_(999)
        env.serve_id += 1
        recorder.act_inference(obs)
        data = recorder.tensors()
        self.assertEqual(data['observations'].shape, (9, 115))
        self.assertTrue(torch.equal(data['observations'][:5], original_obs[:5]))
        self.assertTrue(torch.equal(data['observations'][5:], original_obs[1:5] + 1000))
        expected_actions = torch.tensor(np.asarray([scripts[i][0] for i in range(5)] +
                                                   [scripts[i][1] for i in range(1, 5)]))
        self.assertTrue(torch.equal(data['actions'], expected_actions))
        self.assertEqual(data['trajectory_ids'].tolist(), [0, 1, 2, 3, 4, 1, 2, 3, 4])
        self.assertEqual(data['ticks'].tolist(), [0] * 5 + [1] * 4)
        self.assertEqual(data['phases'].tolist(), [0] * 5 + [1] * 4)


class FeedbackInterventionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).with_name('pace_bc_rollout.py')
        spec = importlib.util.spec_from_file_location('bc_feedback_unit_subject', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        cls.intervene = staticmethod(module.intervene_observation)

    def test_whole_history_changes_only_requested_fields_in_an_independent_copy(self):
        obs = torch.arange(7 * 115, dtype=torch.float32).reshape(7, 115)
        references = [torch.arange(3 * 115, dtype=torch.float32).reshape(3, 115) + 10000 * (i + 1)
                      for i in range(5)]
        original = obs.clone()
        saved_references = [reference.clone() for reference in references]
        active = torch.ones(5, dtype=torch.bool)
        for condition in ('baseline', 'previous_action', 'velocity', 'both'):
            with self.subTest(condition=condition):
                result, applied = self.intervene(obs, references, 1, active, condition)
                actual = result.reshape(7, 5, 23)
                initial = obs.reshape(7, 5, 23)
                for i in range(5):
                    reference = references[i][1].reshape(5, 23)
                    self.assertTrue(torch.equal(actual[i, :, :6], initial[i, :, :6]))
                    self.assertTrue(torch.equal(actual[i, :, 18:], initial[i, :, 18:]))
                    expected_velocity = reference[:, 6:12] if condition in ('velocity', 'both') else initial[i, :, 6:12]
                    expected_previous = reference[:, 12:18] if condition in ('previous_action', 'both') else initial[i, :, 12:18]
                    self.assertTrue(torch.equal(actual[i, :, 6:12], expected_velocity))
                    self.assertTrue(torch.equal(actual[i, :, 12:18], expected_previous))
                self.assertEqual(applied.tolist(), [condition != 'baseline'] * 5 + [False, False])
                self.assertTrue(torch.equal(result[5:], obs[5:]))
                # Even baseline is a separate input buffer. Actor-side edits
                # cannot mutate the caller's observation or stored examples.
                result.fill_(-999)
                self.assertTrue(torch.equal(obs, original))
                for reference, saved in zip(references, saved_references):
                    self.assertTrue(torch.equal(reference, saved))

    def test_saved_previous_action_lag_and_reset_padding_are_preserved(self):
        actions = torch.arange(5 * 6, dtype=torch.float32).reshape(5, 6) + 1
        reference = torch.zeros(5, 5, 23)
        # At tick 4, the frames are times 0..4: previous actions are
        # reset-zero, a0, a1, a2, a3. The current target a4 is distinct.
        reference[4, 1:, 12:18] = actions[:4]
        obs = torch.full((2, 115), -1.)
        at_reset, _ = self.intervene(obs, [reference.flatten(1)], 0, [True], 'previous_action')
        at_four, _ = self.intervene(obs, [reference.flatten(1)], 4, [True], 'previous_action')
        self.assertTrue(torch.equal(at_reset[0].reshape(5, 23)[:, 12:18], torch.zeros(5, 6)))
        previous = at_four[0].reshape(5, 23)[:, 12:18]
        self.assertTrue(torch.equal(previous, torch.cat((torch.zeros(1, 6), actions[:4]))))
        self.assertFalse(torch.equal(previous[-1], actions[4]))
        self.assertTrue(torch.equal(at_four[1], obs[1]))

    def test_reset_exhausted_and_padding_rows_remain_autonomous(self):
        obs = torch.arange(7 * 115, dtype=torch.float32).reshape(7, 115)
        references = [torch.full((length, 115), 9000. + i) for i, length in enumerate((3, 4, 2, 0, 4))]
        # Row 1 has reset, row 2 has just exhausted its demonstration,
        # row 3 has no reference; rows 5 and 6 are unscored padding.
        result, applied = self.intervene(obs, references, 2, [True, False, True, True, True], 'both')
        self.assertEqual(applied.tolist(), [True, False, False, False, True, False, False])
        for i in (1, 2, 3, 5, 6):
            self.assertTrue(torch.equal(result[i], obs[i]), i)
        for i in (0, 4):
            actual = result[i].reshape(5, 23)
            self.assertTrue(torch.equal(actual[:, 6:18], references[i][2].reshape(5, 23)[:, 6:18]))
        # After every reference has ended, even previously active rows use
        # their current actual observations instead of a stale final frame.
        tail, tail_applied = self.intervene(obs, references, 4, [True] * 5, 'both')
        self.assertTrue(torch.equal(tail, obs))
        self.assertFalse(tail_applied.any())


class InitializationArtifactTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.original = self.root / 'original'
        self.artifacts = self.root / 'bc'
        self.artifacts.mkdir()
        self.cfg = {'serve_bank_sha256': 'fixed-five-bank', 'ppo': {'init_std': .3}}
        self.sources = {'environment': 'unchanged-source'}
        self.policies = {}
        rows = {}
        for seed in (7101, 7102, 7103):
            torch.manual_seed(seed)
            policy = SmallPolicy()
            self.policies[seed] = policy
            initial_dir = self.original / f'A_{seed}'
            initial_dir.mkdir(parents=True)
            initial_path = initial_dir / 'initial.pt'
            torch.save({'seed': seed, 'cfg': self.cfg, 'policy': snapshot(policy)}, initial_path)
            actor_path = self.artifacts / f'actor_{seed}.pt'
            actor_state = {key: value + .1 for key, value in snapshot(policy.actor).items()}
            torch.save({'seed': seed, 'actor': actor_state}, actor_path)
            rows[str(seed)] = dict(path=actor_path.name, sha256=self.digest(actor_path),
                                  original_initial_sha256=self.digest(initial_path), contacts=3)
        demonstrations = self.artifacts / 'demonstrations.pt'
        torch.save({'observations': torch.zeros(5, 115), 'actions': torch.zeros(5, 6),
                    'trajectory_ids': torch.tensor([9378, 10818, 5255, 12250, 14852])}, demonstrations)
        self.manifest = dict(schema='airbot-contact-bc-v1', status='PASS', contact_gate_pass=True,
                             recipe=recipe(), cfg=self.cfg, source_sha256=self.sources,
                             bc_source_sha256=bc_source_hashes(), serve_bank_sha256='fixed-five-bank',
                             demonstration_sha256=self.digest(demonstrations),
                             baseline_directory=str(self.original), actors=rows)
        self.save_manifest()

    @staticmethod
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def save_manifest(self):
        (self.artifacts / 'initialization.json').write_text(json.dumps(self.manifest))

    def assert_rejected_without_mutation(self, seed=7101, policy=None):
        policy = self.policies[7101] if policy is None else policy
        before = snapshot(policy)
        with self.assertRaises(ValueError):
            load_actor_initialization(policy, self.artifacts, seed, self.cfg, self.sources)
        for key, value in policy.state_dict().items():
            self.assertTrue(torch.equal(value, before[key]), key)

    def test_loads_only_actor_and_preserves_original_noise_critic_and_rng(self):
        policy = self.policies[7101]
        before = snapshot(policy)
        rng = torch.get_rng_state().clone()
        provenance = load_actor_initialization(policy, self.artifacts, 7101, self.cfg, self.sources)
        self.assertEqual(provenance['seed'], 7101)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        for key, value in policy.state_dict().items():
            expected = before[key] + .1 if key.startswith('actor.') else before[key]
            self.assertTrue(torch.equal(value, expected), key)

    def test_failed_other_seed_blocks_entire_paired_experiment(self):
        self.manifest['actors']['7103']['contacts'] = 2
        self.save_manifest()
        self.assert_rejected_without_mutation()
        with self.assertRaises(ValueError):
            validate_initialization(self.artifacts, self.cfg, self.sources)

    def test_requires_exact_original_initialization_and_known_seed(self):
        self.assert_rejected_without_mutation(seed=7104)
        with torch.no_grad():
            self.policies[7101].std[0] += .01
        self.assert_rejected_without_mutation()

    def test_changed_artifact_is_rejected_before_loading(self):
        path = self.artifacts / 'actor_7101.pt'
        path.write_bytes(path.read_bytes() + b'changed')
        self.assert_rejected_without_mutation()

    def test_matching_hash_does_not_allow_nonfinite_actor_parameters(self):
        path = self.artifacts / 'actor_7101.pt'
        artifact = torch.load(path, weights_only=False)
        next(iter(artifact['actor'].values())).flatten()[0] = float('nan')
        torch.save(artifact, path)
        self.manifest['actors']['7101']['sha256'] = self.digest(path)
        self.save_manifest()
        self.assert_rejected_without_mutation()

    def test_changed_demonstrations_or_original_checkpoint_are_rejected(self):
        paths = [self.artifacts / 'demonstrations.pt', self.original / 'A_7102' / 'initial.pt']
        for path in paths:
            with self.subTest(path=path.name):
                original = path.read_bytes()
                path.write_bytes(original + b'changed')
                try:
                    self.assert_rejected_without_mutation()
                finally:
                    path.write_bytes(original)

    def make_refinement(self):
        repo = Path(__file__).resolve().parents[1]
        for folder in ('src', 'configs', 'scripts'):
            (self.root / folder).symlink_to(repo / folder, target_is_directory=True)
        (self.root / 'tests').mkdir()
        for name in ('pace_bank.py', 'pace_motion.py'):
            (self.root / 'tests' / name).symlink_to(repo / 'tests' / name)
        source = self.root / 'tests/pace_bc_refine.py'
        source.write_text('# fixture study source\n')
        root_patch = patch('airbot_tt.pace_bc.ROOT', self.root)
        root_patch.start()
        self.addCleanup(root_patch.stop)

        dataset = self.artifacts / 'dataset.pt'
        (self.artifacts / 'demonstrations.pt').rename(dataset)
        self.manifest.update(schema='airbot-contact-refinement-v1',
            recipe=dict(recipe(), candidate=1, trajectory_weighting='equal_ball_then_source_then_trajectory'),
            study_source_sha256={'tests/pace_bc_refine.py': self.digest(source)})
        protocol = {k: self.manifest[k] for k in ('cfg', 'recipe', 'source_sha256', 'bc_source_sha256', 'study_source_sha256')}
        protocol.update(input_sha256={str(dataset): self.digest(dataset)}, dataset_sha256=self.digest(dataset))
        path = self.artifacts / 'protocol.json'
        path.write_text(json.dumps(protocol))
        self.manifest['protocol_sha256'] = self.digest(path)

        from airbot_tt.pace_serves import FIVE_SERVE_IDS
        episodes = [dict(raw_id=raw_id, hit=i < 3, outcome='out' if i < 3 else 'miss')
                    for i, raw_id in enumerate(FIVE_SERVE_IDS)]
        evaluation = dict(total=5, episodes=episodes)
        runs = []
        for seed in recipe()['seeds']:
            row = self.manifest['actors'][str(seed)]
            path = self.artifacts / row['path']
            checkpoint = torch.load(path, weights_only=True)
            checkpoint['protocol_sha256'] = self.manifest['protocol_sha256']
            torch.save(checkpoint, path)
            row['sha256'] = self.digest(path)
            runs.append(dict(seed=seed, contacts=3, actor_sha256=row['sha256'],
                             fitting={'optimizer_steps': recipe()['updates']},
                             evaluation=evaluation, replay_evaluation=evaluation))
        self.save_refinement_results(dict(status='PASS', process_exit_code=0, contact_gate='PASS', runs=runs))
        return source

    def save_refinement_results(self, result):
        path = self.artifacts / 'results.json'
        path.write_text(json.dumps(result))
        self.manifest['evaluation_sha256'] = self.digest(path)
        self.save_manifest()

    def test_refinement_loads_verified_candidate_actor_only(self):
        self.make_refinement()
        policy = self.policies[7101]
        before = snapshot(policy)
        info = load_actor_initialization(policy, self.artifacts, 7101, self.cfg, self.sources)
        self.assertEqual(info['schema'], 'airbot-contact-refinement-v1')
        self.assertEqual(info['demonstration_sha256'], self.digest(self.artifacts / 'dataset.pt'))
        for key, value in policy.state_dict().items():
            self.assertTrue(torch.equal(value, before[key] + .1 if key.startswith('actor.') else before[key]))

    def test_refinement_recomputes_all_seeds_and_reload_before_loading(self):
        self.make_refinement()
        results = (self.artifacts / 'results.json').read_text()
        for failure in ('insufficient_hits', 'changed_reload', 'duplicate_id'):
            with self.subTest(failure=failure):
                result = json.loads(results)
                run = result['runs'][-1]
                if failure == 'insufficient_hits':
                    for name in ('evaluation', 'replay_evaluation'):
                        run[name]['episodes'][2]['hit'] = False
                elif failure == 'changed_reload':
                    run['replay_evaluation']['episodes'][0]['outcome'] = 'wrong_bounce'
                else:
                    run['evaluation']['episodes'][1]['raw_id'] = run['evaluation']['episodes'][0]['raw_id']
                self.save_refinement_results(result)
                self.assert_rejected_without_mutation()

    def test_refinement_rejects_changed_inputs_and_actor_before_loading(self):
        source = self.make_refinement()
        for path in (source, *(self.artifacts / name for name in ('dataset.pt','protocol.json','results.json','actor_7103.pt'))):
            with self.subTest(path=path.name):
                before = path.read_bytes()
                try:
                    path.write_bytes(before + b'changed')
                    self.assert_rejected_without_mutation()
                finally:
                    path.write_bytes(before)


class ResearchInitializationTests(unittest.TestCase):
    """Exercise the real, immutable candidate2 transfer without any simulation."""

    @classmethod
    def setUpClass(cls):
        cls.root = Path(__file__).resolve().parents[1]
        cls.directory = cls.root / '.agents/runs/foundation/m7/deepmind_five/refinement/candidate_2'
        cls.manifest = json.loads((cls.directory / 'initialization.json').read_text())
        cls.bank_sha = cls.manifest['serve_bank_sha256']
        cls.provenance = validate_research_initialization(cls.directory, cls.bank_sha)
        spec = importlib.util.spec_from_file_location('research_bc_runner', cls.root / 'scripts/train_pace.py')
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        cls.actor_critic, _ = runner.original_ppo()
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def policy(self, seed=7101):
        torch.manual_seed(seed)
        cfg = self.manifest['cfg']['ppo']
        return self.actor_critic(115, 200, 6, actor_hidden_dims=cfg['hidden'],
                                 critic_hidden_dims=cfg['hidden'], activation='elu', init_noise_std=cfg['init_std'])

    def test_historical_three_seed_artifacts_load_only_actor_and_preserve_rng(self):
        self.assertEqual([self.provenance['actors'][str(s)]['contacts'] for s in (7101, 7102, 7103)], [3, 4, 3])
        self.assertEqual(self.provenance['historical_cfg'], self.manifest['cfg'])
        self.assertTrue(self.provenance['historical_source_mappings'])
        for seed in (7101, 7102, 7103):
            with self.subTest(seed=seed):
                policy = self.policy(seed)
                before, rng = snapshot(policy), torch.get_rng_state().clone()
                result = load_research_actor(policy, self.directory, seed, self.provenance)
                actor = torch.load(self.directory / f'actor_{seed}.pt', weights_only=True)['actor']
                self.assertTrue(result['critic_unchanged'] and result['std_unchanged'])
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                for name, value in policy.state_dict().items():
                    expected = actor[name.removeprefix('actor.')] if name.startswith('actor.') else before[name]
                    self.assertTrue(torch.equal(value, expected), name)

    def test_wrong_bank_or_modified_evidence_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_research_initialization(self.directory, '0' * 64)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'verification.json'
            evidence = json.loads(Path(self.provenance['historical_verification']['path']).read_text())
            evidence['bank_replay']['per_seed_hit_legal_target']['candidate2_bc'][0][0] = 5
            path.write_text(json.dumps(evidence))
            with self.assertRaisesRegex(ValueError, 'verification changed'):
                validate_research_initialization(self.directory, self.bank_sha, path)

    def test_wrong_seed_modified_provenance_or_prechanged_std_cannot_mutate_actor(self):
        for kind in ('seed', 'provenance', 'std'):
            with self.subTest(kind=kind):
                policy = self.policy()
                provenance = json.loads(json.dumps(self.provenance))
                seed = 7102 if kind == 'seed' else 7101
                if kind == 'provenance':
                    provenance['actors']['7101']['sha256'] = '0' * 64
                if kind == 'std':
                    with torch.no_grad():
                        policy.std.fill_(.1)
                before = snapshot(policy)
                with self.assertRaises(ValueError):
                    load_research_actor(policy, self.directory, seed, provenance)
                self.assertTrue(all(torch.equal(value, before[name]) for name, value in policy.state_dict().items()))


class M74ActorTransferTests(unittest.TestCase):
    """Small real-artifact transfer checks; no replay or training claims."""

    @classmethod
    def setUpClass(cls):
        cls.root = Path(__file__).resolve().parents[1]
        cls.spec = json.loads((cls.root / 'configs/pace_return_synthetic.json').read_text())['actor_initialization']
        cls.provenance = validate_m74_actor_transfer(cls.spec)
        spec = importlib.util.spec_from_file_location('m74_transfer_runner', cls.root / 'scripts/train_pace.py')
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        cls.actor_critic, _ = runner.original_ppo()
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def policy(self, seed=7101):
        torch.manual_seed(seed)
        return self.actor_critic(115, 200, 6, actor_hidden_dims=[512, 512, 128],
                                 critic_hidden_dims=[512, 512, 128], activation='elu', init_noise_std=.3)

    def test_all_three_real_actors_preserve_fresh_critic_std_and_rng(self):
        self.assertEqual([self.provenance['historical_evaluations'][str(s)]['outcomes']['legal_return']
                          for s in (7101, 7102, 7103)], [16, 2, 16])
        for seed in (7101, 7102, 7103):
            policy = self.policy(seed)
            before, rng = snapshot(policy), torch.get_rng_state().clone()
            result = load_m74_actor(policy, self.spec, seed, self.provenance)
            saved = torch.load(self.provenance['checkpoints'][str(seed)]['path'], map_location='cpu', weights_only=False)['policy']
            self.assertTrue(result['actor_only'] and result['critic_unchanged'] and result['std_unchanged'])
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            for name, value in policy.state_dict().items():
                self.assertTrue(torch.equal(value, saved[name] if name.startswith('actor.') else before[name]), name)

    def test_changed_identity_or_protected_source_is_rejected(self):
        from airbot_tt.pace_bc import sha256
        for key in ('protocol', 'integration_verification', 'combined', 'policy_sha256'):
            spec = json.loads(json.dumps(self.spec))
            spec[key]['7103' if key == 'policy_sha256' else 'sha256'] = '0' * 64
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_m74_actor_transfer(spec)
        def changed(path):
            return '0' * 64 if Path(path) == self.root / 'configs/ball.json' else sha256(path)
        with patch('airbot_tt.pace_bc.sha256', side_effect=changed), self.assertRaisesRegex(ValueError, 'protected source'):
            validate_m74_actor_transfer(self.spec)

    def test_invalid_provenance_checkpoint_or_architecture_cannot_mutate_policy(self):
        for kind in ('provenance', 'seed', 'checkpoint', 'architecture'):
            with self.subTest(kind=kind):
                policy = SmallPolicy() if kind == 'architecture' else self.policy()
                provenance = json.loads(json.dumps(self.provenance))
                if kind == 'provenance':
                    provenance['historical_cfg']['ppo']['steps'] = 1
                before = snapshot(policy)
                if kind == 'checkpoint':
                    saved = torch.load(self.provenance['checkpoints']['7101']['path'], map_location='cpu', weights_only=False)
                    saved['policy']['actor.0.weight'][0, 0] = float('nan')
                    with patch('airbot_tt.pace_bc.torch.load', return_value=saved), self.assertRaises(ValueError):
                        load_m74_actor(policy, self.spec, 7101, provenance)
                else:
                    with self.assertRaises(ValueError):
                        load_m74_actor(policy, self.spec, 9999 if kind == 'seed' else 7101, provenance)
                self.assertTrue(all(torch.equal(value, before[name]) for name, value in policy.state_dict().items()))


class DynamicServeBankTests(unittest.TestCase):
    """Use the real audited states; these checks do not run a simulator."""

    @classmethod
    def setUpClass(cls):
        from airbot_tt.config import ROOT
        from airbot_tt.pace_serves import DynamicServeBank
        cls.path = ROOT / '.agents/runs/foundation/m7/return_study/dynamic_course/manifest.json'
        cls.slow = DynamicServeBank(cls.path, 'slow101')
        cls.full = DynamicServeBank(cls.path, 'full201')

    def test_real_train_cohort_stage_membership_and_sampling_mass(self):
        slow, full = self.slow, self.full
        self.assertEqual((slow.states.shape, full.states.shape), ((101, 6), (201, 6)))
        self.assertEqual([len(c) for c in slow.cell_indices], [45, 8, 8, 40])
        self.assertEqual([len(c) for c in full.cell_indices], [87, 15, 21, 78])
        self.assertEqual(slow.sha256, full.sha256)
        self.assertNotEqual(slow.stage_name, full.stage_name)
        cutoff = full.manifest['selection']['original_train_speed_median_m_s']
        self.assertEqual([r['id'] for r in slow.rows],
                         [r['id'] for r in full.rows if r['initial_speed_m_s'] <= cutoff])
        self.assertTrue(all(r['split'] == 'train' for r in full.rows))
        foreign = set(full.manifest['source']['eligible_splits']['validation']['raw_ids'])
        foreign.update(full.manifest['source']['eligible_splits']['test']['raw_ids'])
        self.assertFalse(foreign.intersection(r['id'] for r in full.rows))
        for bank in (slow, full):
            self.assertFalse(bank.states.flags.writeable)
            self.assertFalse(bank.weights.flags.writeable)
            for cell in bank.cell_indices:
                self.assertAlmostEqual(float(bank.weights[cell].sum()), .25)
                np.testing.assert_array_equal(bank.weights[cell], np.full(len(cell), .25 / len(cell)))
        self.assertGreater(slow.weights[slow.cell_indices[1][0]],
                           slow.weights[slow.cell_indices[0][0]])

    def test_modified_source_state_split_selection_or_weights_are_rejected(self):
        from airbot_tt.pace_serves import DynamicServeBank
        changes = (
            lambda m: m['source']['input_sha256'].__setitem__('configs/deepmind_audit.json', '0' * 64),
            lambda m: m['rows'][0]['state'].__setitem__(0, m['rows'][0]['state'][0] + .001),
            lambda m: m['rows'][0].update(initial_speed_m_s=m['rows'][0]['initial_speed_m_s'] + 1e-6),
            lambda m: m['rows'][0].update(split='validation'),
            lambda m: m['rows'][0].update(id=m['source']['eligible_splits']['test']['raw_ids'][0]),
            lambda m: m['rows'].pop(),
            lambda m: m['selection'].update(original_train_speed_median_m_s=5.057),
            lambda m: m['stages'][0]['cells'][0].update(cell_probability=.5),
            lambda m: m['rows'][0]['sampling_probability'].update(full201=1 / 201),
            lambda m: m['stages'][0]['evaluation'].update(denominator_per_policy=100),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'changed.json'
            for index, change in enumerate(changes):
                manifest = json.loads(self.path.read_text())
                change(manifest)
                path.write_text(json.dumps(manifest))
                with self.subTest(change=index), self.assertRaises(ValueError):
                    DynamicServeBank(path)
        with self.assertRaises(ValueError):
            DynamicServeBank(self.path, 'test')

    def test_actual_draws_balance_cells_and_reproduce_independent_env_streams(self):
        sampler = self.slow.make_cycles(3, 7101)
        reference = self.slow.make_cycles(3, 7101)
        observed = []
        for tick in range(40):
            for _ in range(tick % 4):
                sampler.next(0)
            sampler.next(2)
            observed.append(sampler.next(1))
        self.assertEqual(observed, [reference.next(1) for _ in range(40)])
        sampler.reseed(7101)
        self.assertEqual(observed, [sampler.next(1) for _ in range(40)])
        draws = [sampler.next(0) for _ in range(4096)]
        self.assertEqual(set(draws), set(range(101)))
        counts = [sum(index in cell for index in draws) for cell in self.slow.cell_indices]
        for count in counts:
            self.assertLess(abs(count / len(draws) - .25), .04)
        with self.assertRaises(IndexError):
            sampler.next(3)


if __name__ == '__main__':
    unittest.main()
