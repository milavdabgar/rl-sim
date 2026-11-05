"""Berkeley Humanoid Lite biped tasks + "Desi-Lite" variants (Indian-retail actuators).

Stage 0 of planning/desi-biped/DESIGN.md: before buying anything, check in simulation whether the
BHL 12-DOF biped still learns to walk when each joint is limited to what the Indian actuator
(5010 360KV motor + 15:1 printed cycloid + ST B-G431B-ESC1 at its 20 A limit) can deliver.
Torque estimate: Kt ~= 8.27/KV = 0.023 N·m/A -> 0.023 x 20 A x 15 x ~0.9 eff = ~6.2 N·m peak;
continuous (thermal, ~15 A) ~4.7 N·m.

Tasks registered (BHL's own biped env/agent unchanged except the actuator limits):
  Velocity-Berkeley-Humanoid-Lite-Biped-v0   upstream reference: effort 6 N·m, vel 10 rad/s
  Velocity-DesiLite-Biped-6Nm-v0             Indian actuator, peak estimate (6 N·m)
  Velocity-DesiLite-Biped-4p5Nm-v0           Indian actuator, pessimistic/continuous (4.5 N·m)
  Velocity-DesiLite-Biped-3p5Nm-v0           stress test: where does walking break? (3.5 N·m)
  Velocity-DesiLite-Biped-8108-v0            4.5 N·m + D8108 on knee/ankle pitch (16 N·m, +0.3 kg each)
  Velocity-DesiLite-Biped-25to1-v0           4.5 N·m + 25:1 cycloid on knee/ankle pitch (7.5 N·m)
  Velocity-DesiLite-Humanoid-8108-v0         FULL 22-joint humanoid (upstream BHL humanoid: + 2 x 5-joint
                                             arms on the 5010 joint at 4.5 N·m), legs as the 8108 variant
Upstream code: references/berkeley-humanoid-lite (MIT), loaded from source via sys.path (not
pip-installed, so the training venv is untouched).
"""
import os
import sys

BHL = os.path.expanduser("~/code/rl-sim/references/berkeley-humanoid-lite/source")
for sub in ("berkeley_humanoid_lite", "berkeley_humanoid_lite_assets"):
    p = os.path.join(BHL, sub)
    if p not in sys.path:
        sys.path.insert(0, p)


def _desi_cfg(base_cls, effort):
    from isaaclab.utils import configclass

    @configclass
    class DesiCfg(base_cls):
        def __post_init__(self):
            super().__post_init__()
            for act in self.scene.robot.actuators.values():
                act.effort_limit = effort
                act.effort_limit_sim = effort

    DesiCfg.__name__ = f"DesiLiteBiped{str(effort).replace('.', 'p')}NmEnvCfg"
    return DesiCfg


# Upgrade variants for the 4 torque-starved joints (knee pitch + ankle pitch), from the C221 torque
# measurement (results_desi/torque_C221.json): at 6 N·m those joints are pinned at the limit 10-14% of
# the time with p99 demand 13-15 N·m, while hips/ankle-roll stay below ~7 N·m.
#   8108:  Robu Pro-Range D8108 100KV (Rs 9,239, in stock) on those 4 joints, 15:1 cycloid:
#          Kt ~= 8.27/100 = 0.083 N·m/A -> 0.083 x 15 A x 15 x 0.9 ~= 16.8 N·m continuous -> 16 N·m;
#          rotor inertia ~4x the 5010 -> armature x4; +0.3 kg per motor+housing on the parent link.
#   25to1: same 5010 motor, 25:1 printed cycloid on those 4 joints: 0.023 x 15 A x 25 x 0.9 ~= 7.8 N·m
#          -> 7.5 N·m; reflected inertia x (25/15)^2 = 2.8; no mass change.
# All other joints stay at the Desi-Lite pessimistic 4.5 N·m.
STRONG = ["leg_.*_knee_pitch_joint", "leg_.*_ankle_pitch_joint"]
VARIANTS = {  # name: (strong effort, knee armature, ankle-pitch armature, extra kg on parent links)
    "8108": (16.0, 0.028, 0.008, 0.3),
    "25to1": (7.5, 0.019, 0.0056, 0.0),
    # weight-uncertainty check: Robu's D8108 page lists both 297 g and 620 g; +0.55 kg per upgraded
    # joint covers the heavy case (motor + larger printed housing)
    "8108heavy": (16.0, 0.028, 0.008, 0.55),
}


def bend_down_hip_height(env, asset_cfg, standing_height: float = 0.45, crouch_height: float = 0.33,
                         period: float = 4.0):
    """LeRobot's bend-down reward (C065/C070) ported to the biped: squared error between the mean hip
    height and a cosine target easing standing -> crouch -> standing every `period` s.
    Uses the hip_roll links, not the "base" body: this USD's base-body origin sits near the ground
    (measured: base z -0.09 m, hips 0.45 m, feet 0.05 m while the C228 policy walks)."""
    import math

    import torch

    asset = env.scene[asset_cfg.name]
    hips = asset.find_bodies("leg_.*_hip_roll")[0]
    z = asset.data.body_pos_w[:, hips, 2].mean(dim=1) - env.scene.env_origins[:, 2]
    t = env.episode_length_buf.float() * env.step_dt
    blend = 0.5 * (1.0 + torch.cos(2.0 * math.pi * t / period))
    return torch.square(z - (crouch_height + blend * (standing_height - crouch_height)))


# ---- gait-quality fixes (2026-09-29), from video review of C233/C235 ------------------------------
# (1) narrow stance / near-crossing feet at speed and in crouch -> humanoid-gym style feet-distance
#     penalty; (2) time-based bend target failed (the policy cannot see the clock, so it holds one
#     average crouch, C234/C235 hip range only 3-5 cm) -> a COMMANDED hip height the policy observes.
H_MIN, H_MAX, H_PERIOD_S = 0.33, 0.47, 4.0


def _hip_height(env, asset):
    hips = asset.find_bodies("leg_.*_hip_roll")[0]
    return asset.data.body_pos_w[:, hips, 2].mean(dim=1) - env.scene.env_origins[:, 2]


def _height_command(env):
    """Per-env target hip height, resampled uniformly in [H_MIN, H_MAX] at episode start and every
    H_PERIOD_S seconds (once per env step, guarded by the global step counter)."""
    import torch

    if not hasattr(env, "_desi_h_cmd"):
        env._desi_h_cmd = torch.full((env.num_envs,), H_MAX, device=env.device)
        env._desi_h_step = -1
    if getattr(env.cfg, "desi_h_external", False):   # touch task: the object placement event sets the height
        return env._desi_h_cmd
    if env._desi_h_step != env.common_step_counter:
        env._desi_h_step = env.common_step_counter
        period = max(1, int(round(H_PERIOD_S / env.step_dt)))
        resample = (env.episode_length_buf % period) == 0
        n = int(resample.sum())
        if n:
            # optional curriculum (cfg.desi_h_ramp_steps > 0): the lowest commanded height eases from
            # H_MAX - 0.03 down to H_MIN linearly over that many env steps (shallow crouches first)
            ramp = getattr(env.cfg, "desi_h_ramp_steps", 0)
            frac = min(1.0, env.common_step_counter / ramp) if ramp else 1.0
            lo = (H_MAX - 0.03) - frac * ((H_MAX - 0.03) - H_MIN)
            env._desi_h_cmd[resample] = lo + (H_MAX - lo) * torch.rand(n, device=env.device)
    return env._desi_h_cmd


def obs_height_command(env, asset_cfg=None):
    return ((_height_command(env) - 0.40) * 5.0).unsqueeze(-1)


def track_height_command_exp(env, asset_cfg, std: float = 0.03):
    import torch

    err = _hip_height(env, env.scene[asset_cfg.name]) - _height_command(env)
    return torch.exp(-torch.square(err / std))


def feet_too_close(env, asset_cfg, min_dist: float = 0.10):
    """Lateral (base-frame y) distance between the feet below min_dist, in metres (penalty)."""
    import isaaclab.utils.math as math_utils
    import torch

    asset = env.scene[asset_cfg.name]
    feet = asset.find_bodies("leg_.*_ankle_roll")[0]
    rel_w = asset.data.body_pos_w[:, feet[0]] - asset.data.body_pos_w[:, feet[1]]
    rel_b = math_utils.quat_apply_inverse(asset.data.root_quat_w, rel_w)
    return torch.clamp(min_dist - rel_b[:, 1].abs(), min=0.0)


# ---- arm reaching (2026-10-05): first manipulation skill on the full humanoid ----------------------
# Right-hand target, expressed relative to the right shoulder in the robot's base frame, resampled per env
# every R_PERIOD_S seconds from a box in front of / below the shoulder; observed by the policy.
R_LO, R_HI, R_PERIOD_S = (0.08, -0.22, -0.30), (0.30, -0.02, 0.05), 4.0


def _reach_bodies(asset):
    if not hasattr(asset, "_desi_reach_ids"):
        try:
            hand = asset.find_bodies("arm_right_hand_link")[0][0]
        except Exception:
            hand = asset.find_bodies("arm_right_elbow_roll")[0][0]
        asset._desi_reach_ids = (asset.find_bodies("arm_right_shoulder_pitch")[0][0], hand)
    return asset._desi_reach_ids


def _reach_command(env):
    import torch

    if not hasattr(env, "_desi_r_cmd"):
        env._desi_r_cmd = torch.zeros(env.num_envs, 3, device=env.device)
        env._desi_r_step = -1
    if env._desi_r_step != env.common_step_counter:
        env._desi_r_step = env.common_step_counter
        period = max(1, int(round(R_PERIOD_S / env.step_dt)))
        resample = (env.episode_length_buf % period) == 0
        n = int(resample.sum())
        if n:
            lo = torch.tensor(R_LO, device=env.device); hi = torch.tensor(R_HI, device=env.device)
            env._desi_r_cmd[resample] = lo + (hi - lo) * torch.rand(n, 3, device=env.device)
    return env._desi_r_cmd


def _hand_rel_shoulder_b(env, asset):
    import isaaclab.utils.math as math_utils

    sh, hand = _reach_bodies(asset)
    rel_w = asset.data.body_pos_w[:, hand] - asset.data.body_pos_w[:, sh]
    return math_utils.quat_apply_inverse(asset.data.root_quat_w, rel_w)


def obs_reach_command(env, asset_cfg=None):
    return _reach_command(env) * 5.0


def track_reach_exp(env, asset_cfg, std: float = 0.06):
    import torch

    err = _hand_rel_shoulder_b(env, env.scene[asset_cfg.name]) - _reach_command(env)
    return torch.exp(-torch.square(err).sum(dim=1) / std ** 2)


# ---- pick-and-place stage 1: TOUCH (2026-10-14) -------------------------------------------------------
# A 5 cm, 0.3 kg box rests on a floating 25x30 cm table top placed in front of the robot's right shoulder. Every
# T_PERIOD_S (and at reset) the robot gets a new commanded hip height h (the crouch skill it already has) and the
# table + box are re-placed so the box sits at a reachable spot for that crouch:
#   box centre - right shoulder (base frame): x in T_LO..T_HI etc.; shoulder z = hip z + SH_ABOVE_HIP (MJCF FK).
# The policy observes the box centre relative to its right shoulder (base frame) in the slot the reach target
# used, so reach/crouch policies (C302/C306) warm-start without padding. Reward: hand-tip distance to the box
# (dense) + REAL hand-box contact from a contact sensor on the box (no attach shortcut) - knocking the box away.
T_LO, T_HI, T_PERIOD_S = (0.18, -0.18, -0.30), (0.30, -0.04, -0.12), 5.0
SH_OFF_B, SH_ABOVE_HIP = (0.0, -0.133), 0.221      # right shoulder rel. base (x, y) and above the hip roll
HAND_TIP = (-0.005, 0.027, -0.108)                 # finger-tip point in the hand-link frame (2x the hand COM offset)
BOX_HALF, TABLE_SIZE = 0.025, (0.25, 0.30, 0.03)


def place_table_box(env, env_ids):
    """Event (reset + interval): new crouch height and a new table/box spot in front of the right shoulder."""
    import isaaclab.utils.math as math_utils
    import torch

    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    n = len(env_ids)
    if n == 0:
        return
    _height_command(env)                                   # make sure the buffer exists
    h = H_MIN + (H_MAX - H_MIN) * torch.rand(n, device=env.device)
    env._desi_h_cmd[env_ids] = h
    robot = env.scene["robot"]
    root = robot.data.root_pos_w[env_ids]
    yaw = math_utils.euler_xyz_from_quat(robot.data.root_quat_w[env_ids])[2]
    lo = torch.tensor(T_LO, device=env.device); hi = torch.tensor(T_HI, device=env.device)
    rel = lo + (hi - lo) * torch.rand(n, 3, device=env.device)          # box centre rel. shoulder, base frame
    bx, by = SH_OFF_B[0] + rel[:, 0], SH_OFF_B[1] + rel[:, 1]
    c, s_ = torch.cos(yaw), torch.sin(yaw)
    ground = env.scene.env_origins[env_ids, 2]
    box = torch.stack([root[:, 0] + c * bx - s_ * by, root[:, 1] + s_ * bx + c * by,
                       ground + h + SH_ABOVE_HIP + rel[:, 2]], dim=1)
    quat = math_utils.quat_from_euler_xyz(torch.zeros_like(yaw), torch.zeros_like(yaw), yaw)
    tx = TABLE_SIZE[0] / 2 - 0.04                           # table near edge 4 cm in front of the box: clear of the torso
    table = torch.stack([box[:, 0] + c * tx, box[:, 1] + s_ * tx,
                         box[:, 2] - BOX_HALF - TABLE_SIZE[2] / 2], dim=1)
    zero = torch.zeros(n, 6, device=env.device)
    env.scene["table"].write_root_pose_to_sim(torch.cat([table, quat], 1), env_ids)
    env.scene["table"].write_root_velocity_to_sim(zero, env_ids)
    env.scene["box"].write_root_pose_to_sim(torch.cat([box + torch.tensor([0, 0, 0.002], device=env.device), quat], 1), env_ids)
    env.scene["box"].write_root_velocity_to_sim(zero, env_ids)
    if not hasattr(env, "_desi_box_home"):
        env._desi_box_home = torch.zeros(env.num_envs, 3, device=env.device)
    env._desi_box_home[env_ids] = box


# ---- touch v2 (2026-10-16), from the C316/C317 videos + a USD check: (1) BHL's hand link has NO collision shape
# (only the forearm does) -> the hand passed through the box and "touches" were forearm bumps: the Touch2 robot USD
# adds a hand capsule (assets/berkeley_humanoid_lite_hand_collider.usda); (2) the kinematic table jumped every 5 s
# while the robot leaned its torso on it -> falls 23-34%: the table now stays put for the whole episode (only the box
# moves on it) and robot-table contact is penalised; (3) box-displacement penalty capped (no "fall to end it" incentive).
HAND_USD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "berkeley_humanoid_lite_hand_collider.usda")


def place_table_v2(env, env_ids, extra_x=(0.0, 0.0), extra_y=(0.0, 0.0), yaw_jitter: float = 0.0):
    """Reset event: crouch height + table for the whole episode (centred on the box region), then a first box.
    extra_x/extra_y/yaw_jitter (TouchWalk): the table starts further away / turned, so the robot must walk to it."""
    import isaaclab.utils.math as math_utils
    import torch

    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    n = len(env_ids)
    if n == 0:
        return
    _height_command(env)
    h = H_MIN + (H_MAX - H_MIN) * torch.rand(n, device=env.device)
    env._desi_h_cmd[env_ids] = h
    robot = env.scene["robot"]
    root = robot.data.root_pos_w[env_ids]
    yaw = math_utils.euler_xyz_from_quat(robot.data.root_quat_w[env_ids])[2]
    dz = T_LO[2] + (T_HI[2] - T_LO[2]) * torch.rand(n, device=env.device)
    # box region centre rel. base (x, y); the table is centred 2 cm beyond it so the near edge clears the torso
    mx = SH_OFF_B[0] + (T_LO[0] + T_HI[0]) / 2 + 0.02
    my = SH_OFF_B[1] + (T_LO[1] + T_HI[1]) / 2
    if extra_x != (0.0, 0.0) or extra_y != (0.0, 0.0):
        mx = mx + extra_x[0] + (extra_x[1] - extra_x[0]) * torch.rand(n, device=env.device)
        my = my + extra_y[0] + (extra_y[1] - extra_y[0]) * torch.rand(n, device=env.device)
    c, s_ = torch.cos(yaw), torch.sin(yaw)
    if yaw_jitter > 0.0:
        yaw = yaw + yaw_jitter * (2.0 * torch.rand(n, device=env.device) - 1.0)
    top = env.scene.env_origins[env_ids, 2] + h + SH_ABOVE_HIP + dz - BOX_HALF
    table = torch.stack([root[:, 0] + c * mx - s_ * my, root[:, 1] + s_ * mx + c * my, top - TABLE_SIZE[2] / 2], dim=1)
    quat = math_utils.quat_from_euler_xyz(torch.zeros_like(yaw), torch.zeros_like(yaw), yaw)
    env.scene["table"].write_root_pose_to_sim(torch.cat([table, quat], 1), env_ids)
    env.scene["table"].write_root_velocity_to_sim(torch.zeros(n, 6, device=env.device), env_ids)
    if not hasattr(env, "_desi_table_pose"):
        env._desi_table_pose = torch.zeros(env.num_envs, 4, device=env.device)   # x, y, top z, yaw
    env._desi_table_pose[env_ids] = torch.stack([table[:, 0], table[:, 1], top, yaw], dim=1)
    replace_box_v2(env, env_ids)


def replace_box_v2(env, env_ids):
    """Reset (via place_table_v2) + interval event: the box goes to a new random spot on the (unmoved) table."""
    import isaaclab.utils.math as math_utils
    import torch

    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    n = len(env_ids)
    if n == 0 or not hasattr(env, "_desi_table_pose"):
        return
    tp = env._desi_table_pose[env_ids]
    # box offset from the table centre (table frame): the box region T_LO..T_HI (x, y), minus the 2 cm shift
    ox = (T_HI[0] - T_LO[0]) * (torch.rand(n, device=env.device) - 0.5) - 0.02
    oy = (T_HI[1] - T_LO[1]) * (torch.rand(n, device=env.device) - 0.5)
    c, s_ = torch.cos(tp[:, 3]), torch.sin(tp[:, 3])
    box = torch.stack([tp[:, 0] + c * ox - s_ * oy, tp[:, 1] + s_ * ox + c * oy, tp[:, 2] + BOX_HALF + 0.002], dim=1)
    quat = math_utils.quat_from_euler_xyz(torch.zeros_like(c), torch.zeros_like(c), tp[:, 3])
    env.scene["box"].write_root_pose_to_sim(torch.cat([box, quat], 1), env_ids)
    env.scene["box"].write_root_velocity_to_sim(torch.zeros(n, 6, device=env.device), env_ids)
    if not hasattr(env, "_desi_box_home"):
        env._desi_box_home = torch.zeros(env.num_envs, 3, device=env.device)
    env._desi_box_home[env_ids] = box


def robot_table_contact(env, min_force: float = 1.0):
    """1 when any robot body other than the right hand/forearm presses on the table (no leaning on it)."""
    f = env.scene["table_contact"].data.force_matrix_w
    return (f.norm(dim=-1).sum(dim=(1, 2)) > min_force).float()


def _box_rel_shoulder_b(env):
    import isaaclab.utils.math as math_utils

    robot = env.scene["robot"]
    sh, _ = _reach_bodies(robot)
    rel_w = env.scene["box"].data.root_pos_w - robot.data.body_pos_w[:, sh]
    return math_utils.quat_apply_inverse(robot.data.root_quat_w, rel_w)


def obs_box_rel(env, asset_cfg=None):
    return _box_rel_shoulder_b(env) * 5.0


def _hand_tip_w(env):
    import isaaclab.utils.math as math_utils
    import torch

    robot = env.scene["robot"]
    _, hand = _reach_bodies(robot)
    off = torch.tensor(HAND_TIP, device=env.device).expand(env.num_envs, 3)
    return robot.data.body_pos_w[:, hand] + math_utils.quat_apply(robot.data.body_quat_w[:, hand], off)


def touch_dist_exp(env, std: float = 0.08):
    import torch

    d2 = torch.square(_hand_tip_w(env) - env.scene["box"].data.root_pos_w).sum(dim=1)
    return torch.exp(-d2 / std ** 2)


def box_hand_force(env):
    f = env.scene["box_contact"].data.force_matrix_w          # (N, 1, M, 3): box vs right forearm/hand
    return f.norm(dim=-1).sum(dim=(1, 2))


def touch_contact(env, min_force: float = 0.5):
    return (box_hand_force(env) > min_force).float()


def box_displacement(env, cap: float = 0.5):
    """Box distance from where it was placed (m); penalty -> touch it, don't swipe it off the table."""
    import torch

    if not hasattr(env, "_desi_box_home"):
        return torch.zeros(env.num_envs, device=env.device)
    return (env.scene["box"].data.root_pos_w - env._desi_box_home).norm(dim=1).clamp(max=cap)


def box_off_table(env, drop: float = 0.02):
    """1 while the box is below the table top (knocked off); the capped displacement term alone made swiping it off cheap."""
    import torch

    if not hasattr(env, "_desi_table_pose"):
        return torch.zeros(env.num_envs, device=env.device)
    return (env.scene["box"].data.root_pos_w[:, 2] < env._desi_table_pose[:, 2] + BOX_HALF - drop).float()


def touch_force_excess(env, soft: float = 15.0, span: float = 50.0):
    """0 for a gentle touch, rising to 1 at soft+span newtons -> touch, don't slap (C318 it3000 hit 137 N)."""
    return ((box_hand_force(env) - soft) / span).clamp(0.0, 1.0)


def obs_goto_command(env, command_name: str = "base_velocity", gain: float = 1.5, deadband: float = 0.04):
    """TouchWalk: the velocity command becomes "walk until the box is in reach" (box rel. shoulder -> centre of the
    reach region, face the table). Written into the command term so track_lin_vel/ang_vel reward following it; on
    the real robot a perception module computes the same command from the box pose."""
    import isaaclab.utils.math as math_utils
    import torch

    cmd = env.command_manager.get_term(command_name).vel_command_b
    if not hasattr(env, "_desi_table_pose"):
        return cmd.clone()
    rel = _box_rel_shoulder_b(env)
    ex = rel[:, 0] - (T_LO[0] + T_HI[0]) / 2
    ey = rel[:, 1] - (T_LO[1] + T_HI[1]) / 2
    far = torch.sqrt(ex ** 2 + ey ** 2) > deadband
    robot_yaw = math_utils.euler_xyz_from_quat(env.scene["robot"].data.root_quat_w)[2]
    eyaw = math_utils.wrap_to_pi(env._desi_table_pose[:, 3] - robot_yaw)
    cmd[:, 0] = torch.where(far, (gain * ex).clamp(-0.3, 0.6), torch.zeros_like(ex))
    cmd[:, 1] = torch.where(far, (gain * ey).clamp(-0.2, 0.2), torch.zeros_like(ey))
    cmd[:, 2] = torch.where(eyaw.abs() > 0.05, eyaw.clamp(-0.5, 0.5), torch.zeros_like(eyaw))
    return cmd.clone()


def yaw_rate_avg_exp(env, std=0.1, tau_s=1.0, command_name="base_velocity"):
    """2026-11-05: reward tracking of the turn command by the yaw rate averaged over ~1 s. The stock term sees the raw
    rate, where the gait's wobble (0.3 rad/s at 5 steps/s) swamps a steady drift (0.05-0.09 rad/s = 50-80 deg in 15 s):
    with std 0.5 such a drift costs under 3% of the term, so nothing asks the policy to walk straight (C392-C395)."""
    import torch

    rate = env.scene["robot"].data.root_ang_vel_b[:, 2]
    if not hasattr(env, "_desi_yaw_avg"):
        env._desi_yaw_avg = torch.zeros_like(rate)
    env._desi_yaw_avg = torch.where(env.episode_length_buf <= 1, torch.zeros_like(rate), env._desi_yaw_avg)
    env._desi_yaw_avg += (rate - env._desi_yaw_avg) * min(1.0, env.step_dt / tau_s)
    err = env.command_manager.get_command(command_name)[:, 2] - env._desi_yaw_avg
    return torch.exp(-err ** 2 / std ** 2)


def scale_effort_limits(env, env_ids, scale_range=(0.8, 1.0)):
    """Startup DR: each env's motors are 0-20% weaker than nominal (per joint) -> margin for real motor strength."""
    import torch

    robot = env.scene["robot"]
    if not hasattr(env, "_desi_effort0"):
        env._desi_effort0 = robot.data.joint_effort_limits.clone()
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    lo, hi = scale_range
    s = lo + (hi - lo) * torch.rand(len(env_ids), env._desi_effort0.shape[1], device=env.device)
    robot.write_joint_effort_limit_to_sim(env._desi_effort0[env_ids] * s, env_ids=env_ids)


def _delayed_joint_action_cls():
    """Joint position action whose new target reaches the motors 0..max_delay_substeps physics steps (5 ms each)
    late, per env, resampled every episode: models CAN-bus + motor-driver latency for sim-to-real."""
    import torch
    from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction

    class DelayedJointPositionAction(JointPositionAction):
        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            self._delay = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
            self._substep = 0
            off = self._offset if isinstance(self._offset, torch.Tensor) else torch.zeros_like(self._raw_actions)
            self._prev_target = off.expand_as(self._raw_actions).clone()
            self._processed_actions = self._prev_target.clone()
            print(f"[DR] delayed joint position action: 0-{cfg.max_delay_substeps} physics steps of latency", flush=True)

        def process_actions(self, actions):
            self._prev_target = self._processed_actions.clone()
            super().process_actions(actions)
            self._substep = 0

        def apply_actions(self):
            new = (self._substep >= self._delay).unsqueeze(1)
            self._asset.set_joint_position_target(torch.where(new, self._processed_actions, self._prev_target),
                                                  joint_ids=self._joint_ids)
            self._substep += 1

        def reset(self, env_ids=None):
            super().reset(env_ids)
            ids = slice(None) if env_ids is None else env_ids
            off = self._offset if isinstance(self._offset, torch.Tensor) else torch.zeros_like(self._raw_actions)
            off = off.expand_as(self._raw_actions)
            self._prev_target[ids] = off[ids]
            self._processed_actions[ids] = off[ids]
            n = self._delay[ids].numel()
            self._delay[ids] = torch.randint(0, self.cfg.max_delay_substeps + 1, (n,), device=self.device)

    globals()["DelayedJointPositionAction"] = DelayedJointPositionAction   # Hydra resolves class_type by "module:name"
    return DelayedJointPositionAction


def _upgrade_cfg(base_cls, strong_effort, knee_arm, ankle_arm, extra_kg, arms=False, shoulder_effort=None):
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.managers import EventTermCfg, RewardTermCfg, SceneEntityCfg
    from isaaclab.utils import configclass
    import isaaclab.envs.mdp as mdp

    @configclass
    class UpgradeCfg(base_cls):
        def __post_init__(self):
            super().__post_init__()
            common = dict(velocity_limit=10.0, stiffness=20, damping=2)
            self.scene.robot.actuators = {
                "hips": ImplicitActuatorCfg(joint_names_expr=["leg_.*_hip_(roll|yaw|pitch)_joint"],
                                            effort_limit=4.5, effort_limit_sim=4.5, armature=0.007, **common),
                "ankle_roll": ImplicitActuatorCfg(joint_names_expr=["leg_.*_ankle_roll_joint"],
                                                  effort_limit=4.5, effort_limit_sim=4.5, armature=0.002, **common),
                "knees": ImplicitActuatorCfg(joint_names_expr=["leg_.*_knee_pitch_joint"],
                                             effort_limit=strong_effort, effort_limit_sim=strong_effort,
                                             armature=knee_arm, **common),
                "ankle_pitch": ImplicitActuatorCfg(joint_names_expr=["leg_.*_ankle_pitch_joint"],
                                                   effort_limit=strong_effort, effort_limit_sim=strong_effort,
                                                   armature=ankle_arm, **common),
            }
            if arms:
                # full humanoid: 10 arm joints on the standard 5010 joint (4.5 N·m, as upstream's 5010
                # arm actuator), upstream arm gains (kp 10, kd 2)
                self.scene.robot.actuators["arms"] = ImplicitActuatorCfg(
                    joint_names_expr=["arm_.*_(shoulder_pitch|shoulder_roll|shoulder_yaw|elbow_pitch|elbow_roll)_joint"],
                    effort_limit=4.5, effort_limit_sim=4.5, velocity_limit=10.0, stiffness=10, damping=2,
                    armature=0.002)
                if shoulder_effort:
                    # hardware-accurate: D8108 on shoulder pitch (16 N·m, armature x4 like the knee upgrade)
                    self.scene.robot.actuators["arms"].joint_names_expr = [
                        "arm_.*_(shoulder_roll|shoulder_yaw|elbow_pitch|elbow_roll)_joint"]
                    self.scene.robot.actuators["shoulder_pitch"] = ImplicitActuatorCfg(
                        joint_names_expr=["arm_.*_shoulder_pitch_joint"], effort_limit=shoulder_effort,
                        effort_limit_sim=shoulder_effort, velocity_limit=10.0, stiffness=10, damping=2,
                        armature=0.008)
            # Stage-4-style skill: off by default (weight 0 changes nothing); enable per run with
            # env.rewards.bend_down_height.weight=-10.0 (LeRobot C070 recipe).
            self.rewards.bend_down_height = RewardTermCfg(
                func=bend_down_hip_height, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot")})
            # gait-quality fixes, off by default (weight 0): env.rewards.feet_too_close.weight=-5.0,
            # env.rewards.track_height_command.weight=1.0 (use the -HeightCmd task, which also adds the
            # commanded height to the policy observation)
            self.rewards.feet_too_close = RewardTermCfg(
                func=feet_too_close, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot"), "min_dist": 0.10})
            self.rewards.track_height_command = RewardTermCfg(
                func=track_height_command_exp, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot")})
            if extra_kg:
                # knee motor lives in the thigh (hip_pitch link), ankle-pitch motor in the shin (knee_pitch link)
                self.events.upgrade_motor_mass = EventTermCfg(
                    func=mdp.randomize_rigid_body_mass, mode="startup",
                    params={"asset_cfg": SceneEntityCfg("robot", body_names=["leg_.*_hip_pitch", "leg_.*_knee_pitch"]),
                            "mass_distribution_params": (extra_kg, extra_kg), "operation": "add"})

    return UpgradeCfg


def register():
    import gymnasium as gym
    import berkeley_humanoid_lite.tasks  # noqa: F401  registers Velocity-Berkeley-Humanoid-Lite-Biped-v0
    from berkeley_humanoid_lite.tasks.locomotion.velocity.config.biped import agents, env_cfg

    for name, effort in (("6Nm", 6.0), ("4p5Nm", 4.5), ("3p5Nm", 3.5)):
        tid = f"Velocity-DesiLite-Biped-{name}-v0"
        if tid in gym.registry:
            continue
        globals()[f"DesiLiteBiped{name}EnvCfg"] = _desi_cfg(env_cfg.BerkeleyHumanoidLiteBipedEnvCfg, effort)
        gym.register(
            id=tid,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": globals()[f"DesiLiteBiped{name}EnvCfg"],
                "rsl_rl_cfg_entry_point": agents.rsl_rl_ppo_cfg.BerkeleyHumanoidLiteBipedPPORunnerCfg,
            },
        )
    from isaaclab.managers import ObservationTermCfg
    from isaaclab.utils import configclass

    base8108 = _upgrade_cfg(env_cfg.BerkeleyHumanoidLiteBipedEnvCfg, *VARIANTS["8108"])

    @configclass
    class DesiLiteBiped8108HeightCmdEnvCfg(base8108):
        def __post_init__(self):
            super().__post_init__()
            self.observations.policy.height_command = ObservationTermCfg(func=obs_height_command)
            if hasattr(self.observations, "critic"):
                self.observations.critic.height_command = ObservationTermCfg(func=obs_height_command)
            self.rewards.track_height_command.weight = 1.0
            self.rewards.feet_too_close.weight = -5.0

    globals()["DesiLiteBiped8108HeightCmdEnvCfg"] = DesiLiteBiped8108HeightCmdEnvCfg
    if "Velocity-DesiLite-Biped-8108-HeightCmd-v0" not in gym.registry:
        gym.register(
            id="Velocity-DesiLite-Biped-8108-HeightCmd-v0",
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={"env_cfg_entry_point": DesiLiteBiped8108HeightCmdEnvCfg,
                    "rsl_rl_cfg_entry_point": agents.rsl_rl_ppo_cfg.BerkeleyHumanoidLiteBipedPPORunnerCfg},
        )
    for name, args in VARIANTS.items():
        tid = f"Velocity-DesiLite-Biped-{name}-v0"
        if tid in gym.registry:
            continue
        cls = _upgrade_cfg(env_cfg.BerkeleyHumanoidLiteBipedEnvCfg, *args)
        cls.__name__ = f"DesiLiteBiped{name}EnvCfg"
        globals()[cls.__name__] = cls
        gym.register(
            id=tid,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": cls,
                "rsl_rl_cfg_entry_point": agents.rsl_rl_ppo_cfg.BerkeleyHumanoidLiteBipedPPORunnerCfg,
            },
        )


    # full 22-joint humanoid (legs = Amir's lower body, arms + torso = Neel's upper body, 2026-09-29)
    if "Velocity-DesiLite-Humanoid-8108-v0" not in gym.registry:
        from berkeley_humanoid_lite.tasks.locomotion.velocity.config.humanoid import agents as h_agents
        from berkeley_humanoid_lite.tasks.locomotion.velocity.config.humanoid import env_cfg as h_env_cfg
        cls = _upgrade_cfg(h_env_cfg.BerkeleyHumanoidLiteEnvCfg, *VARIANTS["8108"], arms=True)
        cls.__name__ = "DesiLiteHumanoid8108EnvCfg"
        globals()[cls.__name__] = cls
        gym.register(
            id="Velocity-DesiLite-Humanoid-8108-v0",
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={"env_cfg_entry_point": cls,
                    "rsl_rl_cfg_entry_point": h_agents.rsl_rl_ppo_cfg.BerkeleyHumanoidLitePPORunnerCfg},
        )

    # 2026-09-29 evening: hardware-accurate shoulders (D8108 on shoulder pitch, as in the v4 BOM) and the
    # commanded-height bend on the full humanoid
    if "Velocity-DesiLite-Humanoid-8108S-v0" not in gym.registry:
        from berkeley_humanoid_lite.tasks.locomotion.velocity.config.humanoid import agents as h_agents
        from berkeley_humanoid_lite.tasks.locomotion.velocity.config.humanoid import env_cfg as h_env_cfg
        hs = _upgrade_cfg(h_env_cfg.BerkeleyHumanoidLiteEnvCfg, *VARIANTS["8108"], arms=True, shoulder_effort=16.0)
        hs.__name__ = "DesiLiteHumanoid8108SEnvCfg"
        globals()[hs.__name__] = hs

        @configclass
        class DesiLiteHumanoid8108SHeightCmdEnvCfg(hs):
            def __post_init__(self):
                super().__post_init__()
                self.observations.policy.height_command = ObservationTermCfg(func=obs_height_command)
                if hasattr(self.observations, "critic"):
                    self.observations.critic.height_command = ObservationTermCfg(func=obs_height_command)
                self.rewards.track_height_command.weight = 1.0
                self.rewards.feet_too_close.weight = -5.0

        globals()["DesiLiteHumanoid8108SHeightCmdEnvCfg"] = DesiLiteHumanoid8108SHeightCmdEnvCfg
        for tid, cfg in (("Velocity-DesiLite-Humanoid-8108S-v0", hs),
                         ("Velocity-DesiLite-Humanoid-8108S-HeightCmd-v0", DesiLiteHumanoid8108SHeightCmdEnvCfg)):
            gym.register(id=tid, entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
                         kwargs={"env_cfg_entry_point": cfg,
                                 "rsl_rl_cfg_entry_point": h_agents.rsl_rl_ppo_cfg.BerkeleyHumanoidLitePPORunnerCfg})

    # 2026-10-05: bend-down with a height curriculum (C269/C277/C278 plateaued at ~6% falls)
    if "Velocity-DesiLite-Humanoid-8108S-HeightCmdCurr-v0" not in gym.registry:
        @configclass
        class DesiLiteHumanoid8108SHeightCmdCurrEnvCfg(DesiLiteHumanoid8108SHeightCmdEnvCfg):
            def __post_init__(self):
                super().__post_init__()
                # 24 env steps per PPO iteration; ramp over the first ~7000 of 12000 iterations
                self.desi_h_ramp_steps = 24 * 7000

        globals()["DesiLiteHumanoid8108SHeightCmdCurrEnvCfg"] = DesiLiteHumanoid8108SHeightCmdCurrEnvCfg
        gym.register(id="Velocity-DesiLite-Humanoid-8108S-HeightCmdCurr-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv",
                     disable_env_checker=True,
                     kwargs={"env_cfg_entry_point": DesiLiteHumanoid8108SHeightCmdCurrEnvCfg,
                             "rsl_rl_cfg_entry_point": h_agents.rsl_rl_ppo_cfg.BerkeleyHumanoidLitePPORunnerCfg})

    # 2026-10-05: right-arm reaching while walking (full humanoid, final walking recipe)
    if "Velocity-DesiLite-Humanoid-8108S-Reach-v0" not in gym.registry:
        from isaaclab.managers import RewardTermCfg as _RT, SceneEntityCfg as _SE

        @configclass
        class DesiLiteHumanoid8108SReachEnvCfg(globals()["DesiLiteHumanoid8108SEnvCfg"]):
            def __post_init__(self):
                super().__post_init__()
                self.observations.policy.reach_command = ObservationTermCfg(func=obs_reach_command)
                if hasattr(self.observations, "critic"):
                    self.observations.critic.reach_command = ObservationTermCfg(func=obs_reach_command)
                self.rewards.track_reach = _RT(func=track_reach_exp, weight=2.0, params={"asset_cfg": _SE("robot")})
                # arm-posture penalties would fight the reach: keep only a light one
                for k in ("joint_deviation_shoulder", "joint_deviation_elbow"):
                    if hasattr(self.rewards, k):
                        getattr(self.rewards, k).weight = -0.1
                self.rewards.feet_too_close.weight = -20.0
                self.rewards.feet_too_close.params["min_dist"] = 0.14

        globals()["DesiLiteHumanoid8108SReachEnvCfg"] = DesiLiteHumanoid8108SReachEnvCfg
        gym.register(id="Velocity-DesiLite-Humanoid-8108S-Reach-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv",
                     disable_env_checker=True,
                     kwargs={"env_cfg_entry_point": DesiLiteHumanoid8108SReachEnvCfg,
                             "rsl_rl_cfg_entry_point": h_agents.rsl_rl_ppo_cfg.BerkeleyHumanoidLitePPORunnerCfg})

    # 2026-10-05: reach v2 -- C281 video: the NON-reaching left arm flailed because both arms' posture
    # penalties were relaxed. Relax only the right arm; keep the left arm at the upstream posture weight.
    if "Velocity-DesiLite-Humanoid-8108S-Reach2-v0" not in gym.registry:
        import isaaclab.envs.mdp as _mdp

        @configclass
        class DesiLiteHumanoid8108SReach2EnvCfg(DesiLiteHumanoid8108SReachEnvCfg):
            def __post_init__(self):
                super().__post_init__()
                for k, j in (("joint_deviation_shoulder", "arm_right_shoulder_.*"), ("joint_deviation_elbow", "arm_right_elbow_.*")):
                    getattr(self.rewards, k).params["asset_cfg"] = _SE("robot", joint_names=[j])
                self.rewards.joint_deviation_left_arm = _RT(
                    func=_mdp.joint_deviation_l1, weight=-1.0, params={"asset_cfg": _SE("robot", joint_names=["arm_left_.*"])})

        globals()["DesiLiteHumanoid8108SReach2EnvCfg"] = DesiLiteHumanoid8108SReach2EnvCfg
        gym.register(id="Velocity-DesiLite-Humanoid-8108S-Reach2-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv",
                     disable_env_checker=True,
                     kwargs={"env_cfg_entry_point": DesiLiteHumanoid8108SReach2EnvCfg,
                             "rsl_rl_cfg_entry_point": h_agents.rsl_rl_ppo_cfg.BerkeleyHumanoidLitePPORunnerCfg})

    # 2026-10-07: crouch + reach (towards pick-and-place): reach v2 + commanded hip height (observed) with the
    # bend-down height curriculum, so the hand can be brought down to table / low-shelf height.
    if "Velocity-DesiLite-Humanoid-8108S-CrouchReach-v0" not in gym.registry:
        @configclass
        class DesiLiteHumanoid8108SCrouchReachEnvCfg(DesiLiteHumanoid8108SReach2EnvCfg):
            def __post_init__(self):
                super().__post_init__()
                self.observations.policy.height_command = ObservationTermCfg(func=obs_height_command)
                if hasattr(self.observations, "critic"):
                    self.observations.critic.height_command = ObservationTermCfg(func=obs_height_command)
                self.rewards.track_height_command.weight = 1.0
                self.desi_h_ramp_steps = 24 * 7000

        globals()["DesiLiteHumanoid8108SCrouchReachEnvCfg"] = DesiLiteHumanoid8108SCrouchReachEnvCfg
        gym.register(id="Velocity-DesiLite-Humanoid-8108S-CrouchReach-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv",
                     disable_env_checker=True,
                     kwargs={"env_cfg_entry_point": DesiLiteHumanoid8108SCrouchReachEnvCfg,
                             "rsl_rl_cfg_entry_point": h_agents.rsl_rl_ppo_cfg.BerkeleyHumanoidLitePPORunnerCfg})

    # 2026-10-09: push robustness (sim-to-real): random velocity kicks every 8-12 s, as in Berkeley's (disabled)
    # push_robot event; for the final walking recipe and for crouch + reach.
    import isaaclab.envs.mdp as _mdp2
    from isaaclab.managers import EventTermCfg as _ET

    def _with_push(base, name):
        @configclass
        class PushCfg(base):
            def __post_init__(self):
                super().__post_init__()
                self.events.push_robot = _ET(func=_mdp2.push_by_setting_velocity, mode="interval",
                                             interval_range_s=(8.0, 12.0),
                                             params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}})
        PushCfg.__name__ = name
        globals()[name] = PushCfg
        return PushCfg

    for tid, base in (("Velocity-DesiLite-Humanoid-8108S-Push-v0", globals()["DesiLiteHumanoid8108SEnvCfg"]),
                      ("Velocity-DesiLite-Humanoid-8108S-CrouchReachPush-v0", DesiLiteHumanoid8108SCrouchReachEnvCfg)):
        if tid not in gym.registry:
            cfg = _with_push(base, tid.replace("Velocity-", "").replace("-v0", "").replace("-", "") + "EnvCfg")
            gym.register(id=tid, entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
                         kwargs={"env_cfg_entry_point": cfg,
                                 "rsl_rl_cfg_entry_point": h_agents.rsl_rl_ppo_cfg.BerkeleyHumanoidLitePPORunnerCfg})

    # 2026-10-14: pick-and-place stage 1 (touch a box on a table), from the crouch+reach skill.
    if "Velocity-DesiLite-Humanoid-8108S-Touch-v0" not in gym.registry:
        import isaaclab.sim as sim_utils
        from isaaclab.assets import RigidObjectCfg
        from isaaclab.sensors import ContactSensorCfg
        from isaaclab.utils.noise import AdditiveUniformNoiseCfg as _Unoise

        @configclass
        class DesiLiteHumanoid8108STouchEnvCfg(globals()["DesiLiteHumanoid8108SCrouchReachEnvCfg"]):
            def __post_init__(self):
                super().__post_init__()
                self.scene.table = RigidObjectCfg(
                    prim_path="{ENV_REGEX_NS}/table",
                    spawn=sim_utils.CuboidCfg(
                        size=TABLE_SIZE, rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
                        collision_props=sim_utils.CollisionPropertiesCfg(),
                        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.38, 0.2))),
                    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.25, -0.15, 0.6)))
                self.scene.box = RigidObjectCfg(
                    prim_path="{ENV_REGEX_NS}/box",
                    spawn=sim_utils.CuboidCfg(
                        size=(2 * BOX_HALF,) * 3, rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                        mass_props=sim_utils.MassPropertiesCfg(mass=0.3),
                        collision_props=sim_utils.CollisionPropertiesCfg(), activate_contact_sensors=True,
                        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.6),
                        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.15, 0.1))),
                    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.25, -0.15, 0.65)))
                self.scene.box_contact = ContactSensorCfg(
                    prim_path="{ENV_REGEX_NS}/box", history_length=1,
                    filter_prim_paths_expr=["{ENV_REGEX_NS}/robot/arm_right_hand_link",
                                            "{ENV_REGEX_NS}/robot/arm_right_elbow_roll"])
                # stand still: the box comes to the robot (walking to it is stage 1b)
                r = self.commands.base_velocity.ranges
                r.lin_vel_x = r.lin_vel_y = r.ang_vel_z = (0.0, 0.0)
                self.commands.base_velocity.heading_command = False
                self.commands.base_velocity.rel_standing_envs = 1.0
                self.events.reset_base.params["velocity_range"] = {k: (0.0, 0.0) for k in ("x", "y", "z", "roll", "pitch", "yaw")}
                self.events.place_table_box = _ET(func=place_table_box, mode="reset")
                self.events.replace_table_box = _ET(func=place_table_box, mode="interval", interval_range_s=(T_PERIOD_S, T_PERIOD_S))
                self.desi_h_external = True
                self.desi_h_ramp_steps = 0
                # the reach-target slot now carries the box position (perception noise ~1 cm)
                self.observations.policy.reach_command = ObservationTermCfg(func=obs_box_rel, noise=_Unoise(n_min=-0.05, n_max=0.05))
                if hasattr(self.observations, "critic"):
                    self.observations.critic.reach_command = ObservationTermCfg(func=obs_box_rel)
                self.rewards.track_reach = None
                self.rewards.touch_dist = _RT(func=touch_dist_exp, weight=2.0, params={"std": 0.08})
                self.rewards.touch_contact = _RT(func=touch_contact, weight=3.0)
                self.rewards.box_displacement = _RT(func=box_displacement, weight=-10.0)

        globals()["DesiLiteHumanoid8108STouchEnvCfg"] = DesiLiteHumanoid8108STouchEnvCfg
        gym.register(id="Velocity-DesiLite-Humanoid-8108S-Touch-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv",
                     disable_env_checker=True,
                     kwargs={"env_cfg_entry_point": DesiLiteHumanoid8108STouchEnvCfg,
                             "rsl_rl_cfg_entry_point": h_agents.rsl_rl_ppo_cfg.BerkeleyHumanoidLitePPORunnerCfg})

    # 2026-10-16: touch v2 (see place_table_v2 notes): hand collider, table fixed per episode, no leaning on it.
    if "Velocity-DesiLite-Humanoid-8108S-Touch2-v0" not in gym.registry:
        @configclass
        class DesiLiteHumanoid8108STouch2EnvCfg(globals()["DesiLiteHumanoid8108STouchEnvCfg"]):
            def __post_init__(self):
                super().__post_init__()
                self.scene.robot.spawn.usd_path = HAND_USD
                # every robot body that has a collision shape, except the right forearm/hand (one match per pattern)
                others = ["base", "arm_right_shoulder_yaw", "arm_left_shoulder_yaw", "arm_left_elbow_roll",
                          "arm_left_hand_link"] + [f"leg_{s}_{j}" for s in ("left", "right")
                                                   for j in ("hip_pitch", "knee_pitch", "ankle_roll")]
                self.scene.table.spawn.activate_contact_sensors = True
                self.scene.table_contact = ContactSensorCfg(
                    prim_path="{ENV_REGEX_NS}/table", history_length=1,
                    filter_prim_paths_expr=["{ENV_REGEX_NS}/robot/" + b for b in others])
                self.events.place_table_box = _ET(func=place_table_v2, mode="reset")
                self.events.replace_table_box = _ET(func=replace_box_v2, mode="interval", interval_range_s=(T_PERIOD_S, T_PERIOD_S))
                self.rewards.robot_table_contact = _RT(func=robot_table_contact, weight=-3.0)
                self.rewards.box_displacement = _RT(func=box_displacement, weight=-5.0, params={"cap": 0.1})

        globals()["DesiLiteHumanoid8108STouch2EnvCfg"] = DesiLiteHumanoid8108STouch2EnvCfg
        gym.register(id="Velocity-DesiLite-Humanoid-8108S-Touch2-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv",
                     disable_env_checker=True,
                     kwargs={"env_cfg_entry_point": DesiLiteHumanoid8108STouch2EnvCfg,
                             "rsl_rl_cfg_entry_point": h_agents.rsl_rl_ppo_cfg.BerkeleyHumanoidLitePPORunnerCfg})

    # Touch v3 (2026-10-17): C318 at it3000 touched every target with no leaning, but slapped the box off the table
    # (137 N) because the displacement penalty is capped at 10 cm -> add box-off-table and excess-force penalties.
    if "Velocity-DesiLite-Humanoid-8108S-Touch3-v0" not in gym.registry:
        @configclass
        class DesiLiteHumanoid8108STouch3EnvCfg(globals()["DesiLiteHumanoid8108STouch2EnvCfg"]):
            def __post_init__(self):
                super().__post_init__()
                self.rewards.box_off_table = _RT(func=box_off_table, weight=-4.0)
                self.rewards.touch_force_excess = _RT(func=touch_force_excess, weight=-2.0, params={"soft": 15.0, "span": 50.0})

        globals()["DesiLiteHumanoid8108STouch3EnvCfg"] = DesiLiteHumanoid8108STouch3EnvCfg
        gym.register(id="Velocity-DesiLite-Humanoid-8108S-Touch3-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv",
                     disable_env_checker=True,
                     kwargs={"env_cfg_entry_point": DesiLiteHumanoid8108STouch3EnvCfg,
                             "rsl_rl_cfg_entry_point": h_agents.rsl_rl_ppo_cfg.BerkeleyHumanoidLitePPORunnerCfg})

    # 2026-10-17: sim-to-real DR (motor latency 0-20 ms, motors 0-20% weaker) on top of Berkeley's friction / mass /
    # PD-gain / joint-offset randomisation; for the generalist (C312) and the push specialist (C308).
    from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg as _JPA

    @configclass
    class DelayedJointPositionActionCfg(_JPA):
        class_type: type = _delayed_joint_action_cls()
        max_delay_substeps: int = 4

    def _with_dr(base, name):
        @configclass
        class DRCfg(base):
            def __post_init__(self):
                super().__post_init__()
                a = self.actions.joint_pos
                self.actions.joint_pos = DelayedJointPositionActionCfg(
                    asset_name=a.asset_name, joint_names=a.joint_names, scale=a.scale,
                    preserve_order=a.preserve_order, use_default_offset=a.use_default_offset)
                self.events.scale_effort = _ET(func=scale_effort_limits, mode="startup",
                                               params={"scale_range": (0.8, 1.0)})
        DRCfg.__name__ = name
        globals()[name] = DRCfg
        return DRCfg

    for tid, base in (("Velocity-DesiLite-Humanoid-8108S-CrouchReachPushDR-v0", globals()["DesiLiteHumanoid8108SCrouchReachPushEnvCfg"]),
                      ("Velocity-DesiLite-Humanoid-8108S-PushDR-v0", globals()["DesiLiteHumanoid8108SPushEnvCfg"])):
        if tid not in gym.registry:
            cfg = _with_dr(base, tid.replace("Velocity-", "").replace("-v0", "").replace("-", "") + "EnvCfg")
            gym.register(id=tid, entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
                         kwargs={"env_cfg_entry_point": cfg,
                                 "rsl_rl_cfg_entry_point": h_agents.rsl_rl_ppo_cfg.BerkeleyHumanoidLitePPORunnerCfg})
    # 2026-11-05: the same DR on the legs-only 8108 biped, for Amir's Stage 2 (legs on the gantry before the upper
    # body exists); the queue row sets the base-mass range for the ballast and electronics.
    if "Velocity-DesiLite-Biped-8108DR-v0" not in gym.registry:
        cfg = _with_dr(globals()["DesiLiteBiped8108EnvCfg"], "DesiLiteBiped8108DREnvCfg")
        gym.register(id="Velocity-DesiLite-Biped-8108DR-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv",
                     disable_env_checker=True,
                     kwargs={"env_cfg_entry_point": cfg,
                             "rsl_rl_cfg_entry_point": agents.rsl_rl_ppo_cfg.BerkeleyHumanoidLiteBipedPPORunnerCfg})

    # 2026-11-05: heading fix (yaw_rate_avg_exp) on the DR walkers, whole robot and legs only; and hand payload for the
    # upper-body project (0-0.5 kg on each hand, drawn per env at startup).
    from isaaclab.managers import RewardTermCfg as _RTY, SceneEntityCfg as _SEY

    def _with_yaw(base, name, carry=False):
        @configclass
        class YawCfg(base):
            def __post_init__(self):
                super().__post_init__()
                self.rewards.yaw_rate_avg = _RTY(func=yaw_rate_avg_exp, weight=2.0, params={"std": 0.1})
                if carry:
                    self.events.hand_payload = _ET(
                        func=_mdp2.randomize_rigid_body_mass, mode="startup",
                        params={"asset_cfg": _SEY("robot", body_names=".*_hand_link"),
                                "mass_distribution_params": (0.0, 0.5), "operation": "add"})
        YawCfg.__name__ = name
        globals()[name] = YawCfg
        return YawCfg

    for tid, base, ag, carry in (
            ("Velocity-DesiLite-Humanoid-8108S-PushDRYaw-v0", "DesiLiteHumanoid8108SPushDREnvCfg", h_agents.rsl_rl_ppo_cfg.BerkeleyHumanoidLitePPORunnerCfg, False),
            ("Velocity-DesiLite-Humanoid-8108S-PushDRYawCarry-v0", "DesiLiteHumanoid8108SPushDREnvCfg", h_agents.rsl_rl_ppo_cfg.BerkeleyHumanoidLitePPORunnerCfg, True),
            ("Velocity-DesiLite-Biped-8108DRYaw-v0", "DesiLiteBiped8108DREnvCfg", agents.rsl_rl_ppo_cfg.BerkeleyHumanoidLiteBipedPPORunnerCfg, False)):
        if tid not in gym.registry:
            cfg = _with_yaw(globals()[base], tid.replace("Velocity-", "").replace("-v0", "").replace("-", "") + "EnvCfg", carry)
            gym.register(id=tid, entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
                         kwargs={"env_cfg_entry_point": cfg, "rsl_rl_cfg_entry_point": ag})

    # 2026-10-17: pick-and-place stage 1b (walk to the table, then touch): the table starts 0.3-1.2 m further
    # away, up to 0.25 m to the side and turned up to 20 deg; the velocity command is computed from the box pose.
    if "Velocity-DesiLite-Humanoid-8108S-TouchWalk-v0" not in gym.registry:
        @configclass
        class DesiLiteHumanoid8108STouchWalkEnvCfg(globals()["DesiLiteHumanoid8108STouch3EnvCfg"]):
            def __post_init__(self):
                super().__post_init__()
                self.events.place_table_box = _ET(func=place_table_v2, mode="reset",
                                                  params={"extra_x": (0.3, 1.2), "extra_y": (-0.25, 0.25),
                                                          "yaw_jitter": 0.35})
                self.observations.policy.velocity_commands = ObservationTermCfg(func=obs_goto_command)
                if hasattr(self.observations, "critic"):
                    self.observations.critic.velocity_commands = ObservationTermCfg(func=obs_goto_command)

        globals()["DesiLiteHumanoid8108STouchWalkEnvCfg"] = DesiLiteHumanoid8108STouchWalkEnvCfg
        gym.register(id="Velocity-DesiLite-Humanoid-8108S-TouchWalk-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv",
                     disable_env_checker=True,
                     kwargs={"env_cfg_entry_point": DesiLiteHumanoid8108STouchWalkEnvCfg,
                             "rsl_rl_cfg_entry_point": h_agents.rsl_rl_ppo_cfg.BerkeleyHumanoidLitePPORunnerCfg})

    # 2026-10-17: walk-to-table + touch with the sim-to-real DR (latency, weaker motors), for the rolling week plan.
    if "Velocity-DesiLite-Humanoid-8108S-TouchWalkDR-v0" not in gym.registry:
        cfg = _with_dr(globals()["DesiLiteHumanoid8108STouchWalkEnvCfg"], "DesiLiteHumanoid8108STouchWalkDREnvCfg")
        gym.register(id="Velocity-DesiLite-Humanoid-8108S-TouchWalkDR-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv",
                     disable_env_checker=True,
                     kwargs={"env_cfg_entry_point": cfg,
                             "rsl_rl_cfg_entry_point": h_agents.rsl_rl_ppo_cfg.BerkeleyHumanoidLitePPORunnerCfg})
