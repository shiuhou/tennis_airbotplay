"""M6 CPU reference teacher and PACE-shaped rewards, SI / local table frame.

Formula provenance: PACE fdb192f8 legged_lab/mdp/rewards.py and T1 config.
Physics, target, invalid masks and physical events are AIRBOT adaptations.
No robot commands or PPO state are handled here.
"""
import json
import numpy as np
from .config import ROOT
from .prediction import predict_ball


def settings():
    return json.loads((ROOT/'configs/pace.json').read_text())


def apex_teacher(state, *, bounced=False, hit=False, config=None):
    """Predict an upcoming *post own-table-bounce* apex, never a fallback point."""
    s = np.asarray(state, dtype=float)
    if s.shape != (6,) or not np.isfinite(s).all():
        raise ValueError('Expected finite six-dimensional ball state.')
    invalid = dict(point=[0., 0., 0.], time_s=0., valid=False)
    if hit or s[3] >= 0 or (bounced and s[5] <= 0):
        return {**invalid, 'reason': 'hit_or_outgoing_or_past_apex'}
    from .ball import load_ball_config
    c = load_ball_config() if config is None else config
    if s[2] < c['table_top_m'] + c['radius_m']:
        return {**invalid, 'reason': 'below_surface'}
    forecast = predict_ball(s, config=c, first_table_event='landing' if bounced else 'bounce')
    after_bounce = bounced
    for event in forecast['events']:
        if event['kind'] == 'bounce':
            if event['position_m'][0] >= 0:
                return {**invalid, 'reason': 'opponent_bounce'}
            after_bounce = True
        if event['kind'] == 'apex' and after_bounce:
            return dict(point=event['position_m'], time_s=event['time_s'], valid=True, reason='valid')
    return {**invalid, 'reason': forecast['termination']}


def return_teacher(state, *, config=None):
    """Call on measured release state, not on first overlap/contact state."""
    s = np.asarray(state, dtype=float)
    if s.shape != (6,) or not np.isfinite(s).all():
        raise ValueError('Expected finite release state.')
    invalid = dict(valid=False, landing=[0., 0., 0.], net_z=0.)
    if s[3] <= 0 or s[0] >= 0:
        return {**invalid, 'reason': 'not_forward_before_net'}
    from .ball import load_ball_config
    c = load_ball_config() if config is None else config
    if s[2] < c['table_top_m']+c['radius_m']:
        return {**invalid, 'reason': 'below_surface'}
    f = predict_ball(s, config=c, first_table_event='landing')
    net = next((e for e in f['events'] if e['kind']=='net_crossing'), None)
    landing = next((e for e in f['events'] if e['kind']=='landing'), None)
    if net is None or landing is None or landing['position_m'][0] <= 0:
        return {**invalid, 'reason': f['termination']}
    return dict(valid=True, landing=landing['position_m'], net_z=net['position_m'][2],
                landing_time_s=landing['time_s'], net_time_s=net['time_s'], reason='valid')


def validate_return_quality_config(cfg):
    """Validate the explicit half-table research variant, not legacy C weights."""
    if cfg.get('schema') != 'half-table-return-v1':
        raise ValueError('Expected half-table-return-v1 reward configuration.')
    for key in ('table_scale_m', 'net_scale_m', 'horizon_s', 'weight', 'legal_return'):
        if not np.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f'{key} must be finite and positive.')
    if cfg['horizon_s'] > 10 or not np.isfinite(cfg['unsafe']) or cfg['unsafe'] >= 0:
        raise ValueError('Invalid return-quality horizon or unsafe penalty.')
    return {**cfg, **{key: float(cfg[key]) for key in
                      ('table_scale_m', 'net_scale_m', 'horizon_s', 'weight', 'legal_return', 'unsafe')}}


def half_table_quality(state, *, cfg, config=None):
    """Score one measured release using counterfactual flight without collisions.

    The infinite table-height plane supplies a continuous miss distance even for
    backward, short, net-low and wide balls. This point is NOT an actual landing
    forecast and never decides success. The caller owns the physical release
    latch; the returned quality is an event amount, without another dt factor.
    """
    from scipy.integrate import solve_ivp
    from .ball import drag_force, load_ball_config

    q = validate_return_quality_config(cfg)
    s = np.asarray(state, dtype=float)
    if s.shape != (6,):
        raise ValueError('Expected a six-dimensional release state.')
    invalid = dict(valid=False, quality=0., plane_xy_m=None,
                   plane_time_s=None, net_z_m=None, net_time_s=None,
                   distance_to_half_table_m=None, crossing_side_error_m=None,
                   net_deficit_m=None, crossed_before_plane=False)
    if not np.isfinite(s).all():
        return {**invalid, 'reason': 'nonfinite_state'}
    c = load_ball_config() if config is None else config
    surface = c['table_top_m'] + c['radius_m']
    if s[0] >= 0:
        return {**invalid, 'reason': 'not_before_net'}
    if s[2] <= surface:
        return {**invalid, 'reason': 'not_above_plane'}

    def rhs(t, value):
        return np.r_[value[3:], drag_force(value[3:], c) / c['mass_kg']
                     + [0, 0, -c['gravity_m_s2']]]

    def plane(t, value):
        return value[2] - surface

    plane.terminal, plane.direction = True, -1

    def net(t, value):
        return value[0]

    net.direction = 1
    flight = solve_ivp(rhs, (0., q['horizon_s']), s, method='DOP853',
                       rtol=1e-9, atol=1e-11, max_step=.02, events=(plane, net))
    if not flight.success:
        return {**invalid, 'reason': 'integration_failed'}
    if not len(flight.t_events[0]):
        return {**invalid, 'reason': 'plane_beyond_horizon'}
    point = flight.y_events[0][0][:2]
    plane_time = float(flight.t_events[0][0])
    crossed = bool(len(flight.t_events[1]))
    if not np.isfinite(point).all():
        return {**invalid, 'reason': 'nonfinite_prediction'}
    half_length, half_width = np.asarray(c['table_size_m'][:2]) / 2
    dx = max(0., -point[0], point[0] - half_length)
    dy = max(0., abs(point[1]) - half_width)
    distance = float(np.hypot(dx, dy))
    net_z = net_time = None
    side_error = 0.
    deficit = c['net_height_m']
    if crossed:
        crossing = flight.y_events[1][0]
        if not np.isfinite(crossing).all():
            return {**invalid, 'reason': 'nonfinite_prediction'}
        net_z, net_time = float(crossing[2]), float(flight.t_events[1][0])
        side_error = float(max(0., abs(crossing[1]) - half_width))
        deficit = max(0., surface + c['net_height_m'] - net_z)
    defect = (distance + side_error) / q['table_scale_m'] + deficit / q['net_scale_m']
    return dict(valid=True, reason='valid', quality=float(1 / (1 + defect)),
                plane_xy_m=point.tolist(), plane_time_s=plane_time,
                net_z_m=net_z, net_time_s=net_time,
                distance_to_half_table_m=distance, crossing_side_error_m=side_error,
                net_deficit_m=float(deficit), crossed_before_plane=crossed)


def guidance_rewards(tcp, teacher, returned=None, *, dt=1/48, cfg=None):
    """Raw, weighted and total components; event caller must enforce once-only.

    Sparse components retain source weight*0.02 per event at any policy rate.
    Dense hit guidance uses actual dt. Sparse task success/regularizers are M7.
    """
    c = settings()['reward'] if cfg is None else cfg
    tcp = np.asarray(tcp, dtype=float)
    if tcp.shape != (3,) or not np.isfinite(tcp).all() or not np.isfinite(dt) or dt <= 0:
        raise ValueError('Invalid TCP or dt.')
    hit = (np.exp(-max(np.linalg.norm(tcp-np.asarray(teacher['point'])), c['hit_floor_m']) /
                  c['hit_std_m']**2) if teacher['valid'] else 0.)
    landing = net = 0.
    if returned is not None and returned['valid']:
        landing = c['landing_intercept']-np.linalg.norm(np.asarray(returned['landing'])[:2]-c['goal_xy_m'])
        net = np.exp(-abs(returned['net_z']-c['net_target_z_m'])/c['net_std_m'])
    raw = dict(hit=float(hit), landing=float(landing), net=float(net))
    weighted = dict(hit=raw['hit']*c['hit_weight']*dt,
                    landing=raw['landing']*c['landing_weight']*c['source_event_dt_s'],
                    net=raw['net']*c['net_weight']*c['source_event_dt_s'])
    return dict(raw=raw, weighted=weighted, total=sum(weighted.values()))


class ReleaseLatch:
    """One scoring release per serve; receives legal phase from ShotEvents.

    Physical contact must end and ball separate along actual TCP normal.
    Timed-out contact is invalid and never retried until reset.
    """
    def __init__(self, max_contact_s=.05):
        self.max_contact_s = max_contact_s
        self.reset()

    def reset(self):
        self.started = None
        self.done = False
        self.reason = 'waiting'

    def update(self, time_s, state, touching, legal_hit, tcp, normal, tcp_velocity):
        if self.done:
            return None
        if touching and legal_hit and self.started is None:
            self.started = time_s
            self.reason = 'contact'
        if self.started is None:
            return None
        if not legal_hit:
            self.done, self.reason = True, 'invalidated'
            return None
        if time_s-self.started > self.max_contact_s:
            self.done, self.reason = True, 'contact_timeout'
            return None
        s = np.asarray(state)
        n = np.asarray(normal)
        separation = np.dot(s[:3]-tcp, n)
        speed = np.dot(s[3:]-tcp_velocity, n)
        if not touching and separation*speed > 0:
            self.done, self.reason = True, 'released'
            return return_teacher(s)
        return None
