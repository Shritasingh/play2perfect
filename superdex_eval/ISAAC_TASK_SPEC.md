# Isaac Lab `tight_insertion` task: numeric spec for the SuperDex port

This spec was written by reading the code on branch `superdex-zero-shot`. Isaac Lab is not installed on this machine, so nothing here comes from a live run.

**How values are resolved.** Each value is resolved in this order:

1. dataclass default (`isaacsimenvs/tasks/play/play_env_cfg.py`, `isaacsimenvs/tasks/precise_assembly/precise_assembly_env_cfg.py`)
2. the YAML overlay `isaacsimenvs/cfg/task/PreciseAssembly.yaml`, applied with `cfg.from_dict(...)`. It is used both in training (`isaacsimenvs/utils/hydra_utils.py:71-79`) and in eval (`evaluation/eval_isaacsim.py:265-278`).
3. runtime overrides in `PreciseAssemblyEnv._configure_problem` (`precise_assembly_env.py:203-292`)
4. for offline eval only, `evaluation/eval_isaacsim.py:_apply_env_overrides` (`:291-327`). `evaluation/eval_offline.py:84-96` uses it.

The **TRAIN** column is what the policy saw during training. The **EVAL** column is what `evaluation/eval_offline.py` uses by default (`--keep-dr` off). When a single value is given, train and eval are the same.

Notation:
- Task id: `Isaacsimenvs-PreciseAssembly-Direct-v0` (`isaacsimenvs/tasks/precise_assembly/__init__.py:30-41`).
- `U(a,b)` is uniform; `N(0,s)` is Gaussian with std `s`.
- "env-local" means the world position minus `scene.env_origins[i]`. All envs are on one grid with spacing 1.2 m, and env origins have z = 0.
- Quaternions are **wxyz inside Isaac Lab**. The policy observation uses **xyzw** (see section 5). Problem files store poses as **xyzw**.

---

## 1. Timing

| Item | Value | Source |
|---|---|---|
| physics dt | **0.00833333333 s** (YAML literal, not exactly 1/120) | `PreciseAssembly.yaml:6`. The dataclass default is `1/120` (`play_env_cfg.py:540`). |
| decimation | **2** physics steps per policy step | `PreciseAssembly.yaml:1`; `play_env_cfg.py:566` |
| policy dt (`env.step_dt` = dt × decimation) | **0.01666666666 s** (≈60 Hz) | Used in the arm action integrator (`action_utils.py:29`) |
| render_interval | 2 (does not affect physics) | `PreciseAssembly.yaml:7` |
| `episode_length_s` | 10.0 s | `PreciseAssembly.yaml:2` |
| `max_episode_length` (Isaac Lab computes `ceil(episode_length_s / step_dt)`) | **601 policy steps** with the YAML dt, because 10/0.01666666666 = 600.00000024 and ceil gives 601. It would be 600 with exactly 1/120. The formula is Isaac Lab's `DirectRLEnv` and was not checked here because Isaac Lab is not installed. | |
| `termination.episode_length: 600` | **Unused.** Nothing reads it (grep). | `PreciseAssembly.yaml:110` |
| Timeout semantics | `truncated = episode_length_buf >= max_episode_length`. `episode_length_buf` is **reset to 0 on every subgoal success**, so the timeout is "601 steps without reaching the next subgoal", not total episode time. | `precise_assembly_env.py:609-611, 675` |
| Isaac Lab `DirectRLEnv.step` order (standard Isaac Lab 2.x, not repo code) | `_pre_physics_step(a)` (action pipeline + wrench DR), then 2× {`_apply_action` (`set_joint_position_target(_cur_targets)`), `write_data_to_sim`, `sim.step`}, then `episode_length_buf += 1`, then `_get_dones`, then `_get_rewards`, then `_reset_idx(done envs)`, then `_get_observations`. The same PD target is held for both substeps. | `play_env.py:67-73` |
| Wrench DR timing | Forces are resampled once per policy step. With `force_decay=0` they are zeroed every step, so a force lasts one policy step (2 substeps). | `action_utils.py:77-130` |

---

## 2. Scene layout

### Frames
- World: Z up, gravity **(0, 0, -9.81) m/s²** (`PreciseAssembly.yaml:8`).
- Ground plane at world z = 0, from `spawn_ground_plane(GroundPlaneCfg())` with Isaac Lab defaults (`precise_assembly/scene_utils.py:171`).
- All positions below are env-local. Env origins have z = 0, so env-local z equals world z.
- `num_envs` is 8192 in training (`PreciseAssembly.yaml:25`) and 1024 in eval (`eval_offline.py:276`). `env_spacing` is 1.2. `replicate_physics=False`.

### Robot base
- Fixed base (`fix_base=True`, `precise_assembly/scene_utils.py:118-124`).
- Root pose: **pos (0.0, 0.8, 0.0), quat wxyz (1, 0, 0, 0)** (`play/utils/scene_utils.py:90-92`).
- Root link is `iiwa14_link_0`. The base is 0.8 m along +y from the table center.

### Table
- Asset: `assets/urdf/table_narrow.urdf`. It is a single box **0.475 (x) × 0.4 (y) × 0.3 (z) m**, with collision and visual at the link origin. URDF mass is 500 kg, but the body is kinematic so mass does not matter (`table_narrow.urdf:10,16`).
- Kinematic, gravity disabled (`precise_assembly/scene_utils.py:140-153`).
- Pose at every reset: **pos (0, 0, table_z), identity quat**.
  - `table_z = table_reset_z + U(-table_reset_z_range, +table_reset_z_range)`.
  - TRAIN: `table_reset_z = 0.38`, range 0.01, so `table_z ∈ [0.37, 0.39]`.
  - EVAL: range 0.0, so `table_z = 0.38` (`eval_isaacsim.py:81`).
  - The pos is the box **center**, so **table top = table_z + 0.15 = 0.53 m (TRAIN ±0.01)**.
  - `_table_half_height = 0.15` is read from the URDF box (`precise_assembly/scene_utils.py:184`).
  - Code: `reset_utils.py:227-274`; YAML `PreciseAssembly.yaml:98-99`.
  - `table_reset_xy = (0, 0)`, `table_reset_xy_range_m = (0, 0)`, `table_reset_yaw_range_deg = 0`. These are dataclass defaults not in the YAML (`play_env_cfg.py:390-396`), so the table has no XY or yaw noise.
- Footprint: x ∈ [-0.2375, 0.2375], y ∈ [-0.2, 0.2].
- Table scale DR is off (`table_scale_range_* = (1,1)`, `play_env_cfg.py:65-70`; the precise_assembly scene builder ignores it anyway).

### Hole (receptive)
- Asset: `assets/urdf/peg_in_hole/holes/hole_tol0p5mm/hole_tol0p5mm.urdf`. It comes from the problem registry; the YAML `receptive_urdf` is overwritten by `_configure_problem` at `precise_assembly_env.py:239,283`.
- One link `hole` made of **5 collision boxes**, in the link frame (origin = bottom center of the base plate):
  - base plate: 0.08 × 0.08 × 0.01 at (0, 0, 0.005), so it spans z ∈ [0, 0.01]
  - x walls: 0.0295 × 0.08 × 0.05 at (±0.02525, 0, 0.035), so the inner faces are at x = ±0.0105
  - y walls: 0.021 × 0.0245 × 0.05 at (0, ±0.02775, 0.035), so the inner faces are at y = ±0.0155
  - The cavity is therefore **0.021 (x) × 0.031 (y) × 0.050 (z) m**, from z = 0.01 to 0.06 (`hole_tol0p5mm.urdf:32-51`).
- Mass 10 kg (irrelevant: kinematic, gravity disabled; `precise_assembly/scene_utils.py:98-113`).
- Pose at every reset (`precise_assembly_env.py:334-369`):
  - `x = 0 + U(-0.1875, 0.1875)` and `y = 0 + U(-0.1, 0.1)` (`PreciseAssembly.yaml:46-47`; these are offsets from `table_reset_xy = (0,0)`).
  - `z = table_top_z + hole_z_offset`, with `hole_z_offset = 0.0`. It is the Problem default and is not set for this problem (`evaluation/problems/__init__.py:94`). So the base plate sits on the table top.
  - Quat: **identity**, because `hole_yaw_range_deg = 0.0` (dataclass default, `precise_assembly_env_cfg.py:47`).
- The hole is sampled independently of the peg, so they can overlap at spawn (see section 8).

### Peg (manipulated object)
- Problem `tight_insertion` maps to internal key `Lpeg_matchedmass.tol0p5mm` (`evaluation/problems/__init__.py:151`). Its object is `lpeg_matchedmass` (`evaluation/problems/peg/objects.py:13-17`).
- URDF: **`assets/urdf/peg_in_hole/lpeg_matchedmass/lpeg_matchedmass.urdf`**. The YAML `object_urdf: assets/urdf/peg_in_hole/peg/peg.urdf` is **overridden** at `precise_assembly_env.py:238,282`, and that file does not exist in the repo.
- Geometry: one link, an **L-shape of 2 collision boxes** in the link frame:
  - main bar 0.25 × 0.03 × 0.02 at the origin
  - tab 0.02 × 0.08 × 0.02 at (0.115, 0.025, 0)
  - The link origin is the main-bar center, **not** the center of mass (`lpeg_matchedmass.urdf:47-54`).
- Inertial: **mass 0.0578 kg**, CoM at (0.02022, 0.004396, 0), ixx 1.615e-05, ixy -2.408e-05, ixz 0, iyy 3.611e-04, iyz 0, izz 3.734e-04 (`lpeg_matchedmass.urdf:55-59`).
- Dynamic, gravity on, `max_depenetration_velocity = 1000`, per-body solver position iterations 4 and velocity iterations 0 (`precise_assembly/scene_utils.py:68-83`).
- Initial pose at every reset (`reset_utils.py:276-306`; `fixed_start_pose = null`):
  - `x = 0 + U(-1,1)·0.1`, `y = 0 + U(-1,1)·0.1`, `z = table_z + 0.25 + U(-1,1)·0.02`. With table_z = 0.38 this is z ≈ 0.63 ± 0.02, i.e. the root is about **0.10 m above the table top**.
  - Orientation is `isaaclab.utils.math.random_orientation`, which is **uniform over SO(3)**.
  - Velocity is zero.
  - Config: `PreciseAssembly.yaml:91-93,100`. The eval keeps this position and orientation noise on purpose (`eval_isaacsim.py:75-77`).
  - The peg is released in mid-air and falls onto the table or hole during the first steps.
- **Object "scale"** (`object_scales` obs and keypoints): **(6.25, 0.75, 0.5)**. This is `rescale_by_factor((0.25, 0.03, 0.02), 25)` in `evaluation/problems/peg/objects.py:15` and is written to `cfg.assets.object_scale` at `precise_assembly_env.py:257,284`.
  - It is **not a metric scale**. No mesh scaling is applied anywhere; the peg uses its true URDF size.
  - It is only used for observation keypoints and the `object_scales` observation (`precise_assembly/scene_utils.py:175-179`).
  - Scale-noise multiplier: `object_scale_noise_multiplier_range = [1.0, 1.0]`, which means none (`PreciseAssembly.yaml:130`).

### Goal visual (`GoalViz`)
- A copy of the peg USD: kinematic, gravity disabled, **collision disabled** (`precise_assembly/scene_utils.py:84-96`).
- Its pose is the current goal pose. Observations and success checks read the goal from `goal_viz.data.root_pos_w / root_quat_w`.

### Physics materials (`apply_physx_material_properties`, `play/utils/scene_utils.py:1444-1526`, called at `play_env.py:52`)
- `modify_asset_frictions: true` (`PreciseAssembly.yaml:37`).
- Every robot shape: static = dynamic = `robot_friction` **0.5**, restitution **0.0**.
- Shapes of the 5 bodies `left_{index,middle,ring,thumb,pinky}_DP`: static = dynamic **1.5**, restitution 0. These bodies include the merged elastomer and fingertip links. Value from `finger_tip_friction`, `PreciseAssembly.yaml:39`.
- Table, object (peg), goal_viz and hole: all **0.5 / 0.5 / restitution 0**. The code assigns the *robot_friction* value to them (`:1456-1459, 1507-1512`). The YAML `object_friction` and `table_friction` (both 0.5) are **not read** on this code path. The values are equal anyway.
- Friction DR is off (`object/fingertip_friction_scale_range = (1,1)`, `play_env_cfg.py:520-521`).
- Friction and restitution combine mode: not set in the repo, so the PhysX/Isaac default applies (average). With average, fingertip–peg gives μ = 1.0, peg–hole 0.5, peg–table 0.5.

### Contact offsets
- Every collision shape of the robot, peg, hole, table and goalviz gets **contactOffset = 0.002 m, restOffset = 0.0 m** (`play/utils/scene_utils.py:66-67, 1426-1429`). This is applied in `_bake_usd` to every prim with `CollisionAPI`.
- Ground plane: Isaac Lab default.

---

## 3. Robot

- URDF: `assets/urdf/kuka_sharpa_description/iiwa14_left_sharpa_adjusted_restricted.urdf` (`PreciseAssembly.yaml:31`). It is the KUKA iiwa14 (7 DOF) plus the left Sharpa hand (22 DOF), 29 DOF in total. The robot spec is `KUKA_SHARPA` (`isaacsimenvs/tasks/play/robots.py:150-222`), selected by `cfg.robot = "kuka_sharpa"` (`play_env_cfg.py:616`).
- Conversion (`play/utils/scene_utils.py:1269-1297, 1351-1356`):
  - `UrdfConverter` with `fix_base=True`, **`merge_fixed_joints=True`**, `self_collision=False`.
  - The joint drive is authored as `force` / `position` with stiffness 0 and damping 0; the actuator cfg then sets the real gains.
  - **Collider approximation for mesh links is not set**, so the Isaac Lab `UrdfConverterCfg` default applies (convex hull).
- Fixed-joint merging:
  - `iiwa14_link_ee`, `sharpa_mount` and `left_hand_C_MC` (the palm) are merged into **`iiwa14_link_7`**.
  - Each `*_elastomer` and `*_fingertip` link is merged into its `*_DP` link.
  - The remaining bodies are named in `robots.py:114-148`.
- **Robot gravity is disabled** (`disable_gravity=True`, `precise_assembly/scene_utils.py:127-139`).
- `max_depenetration_velocity = 1000`.
- Articulation solver: position iterations **8**, velocity iterations **0**.
- **Self-collision is OFF** for the Kuka (`robot_self_collision=False`, `play_env_cfg.py:619`; not in the YAML).

### Joint order
- **The policy uses canonical order** (`KUKA_SHARPA.joint_names_canonical`, `robots.py:100-108,154`):
  - arm: `iiwa14_joint_1..7`
  - hand: thumb (CMC_FE, CMC_AA, MCP_FE, MCP_AA, IP), then index (MCP_FE, MCP_AA, PIP, DIP), middle (same 4), ring (same 4), pinky (CMC, MCP_FE, MCP_AA, PIP, DIP)
  - The full list is in the table below.
- Every policy-facing per-joint quantity uses this order: `joint_pos`, `joint_vel` and `prev_action_targets` in the observation, and the 29-D action.
- Isaac Lab ("Lab") order is the PhysX articulation DOF order, `env.robot.data.joint_names`.
- Permutations (`reset_utils.py:46-53`):
  - `_perm_canon_to_lab[k] = canonical.index(lab_names[k])` turns a canonical tensor into Lab order: `x_lab = x_canon[:, _perm_canon_to_lab]`.
  - `_perm_lab_to_canon[k] = lab_names.index(canonical[k])` gives `x_canon = x_lab[:, _perm_lab_to_canon]`.
- The code only asserts that Lab indices 0..6 are the arm and 7..28 are the hand (`reset_utils.py:44-45`).
- **The exact Lab hand order could not be read without running Isaac.** PhysX orders links breadth-first, so it is very likely:
  - `[arm 1..7, left_1_thumb_CMC_FE, left_2_index_MCP_FE, left_3_middle_MCP_FE, left_4_ring_MCP_FE, left_5_pinky_CMC, left_thumb_CMC_AA, left_index_MCP_AA, left_middle_MCP_AA, left_ring_MCP_AA, left_pinky_MCP_FE, left_thumb_MCP_FE, left_index_PIP, left_middle_PIP, left_ring_PIP, left_pinky_MCP_AA, left_thumb_MCP_AA, left_index_DIP, left_middle_DIP, left_ring_DIP, left_pinky_PIP, left_thumb_IP, left_pinky_DIP]`
  - **For the port this does not matter:** if SuperDex uses canonical order end to end, with each joint's own limits and gains, the permutation is the identity.

### Joint table (canonical order)

| canon idx | joint | lower (rad) | upper (rad) | default q (rad) | stiffness (Nm/rad) | damping (Nm·s/rad) | armature (kg·m²) | effort limit (Nm, URDF) | velocity limit (rad/s, URDF) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | iiwa14_joint_1 | -2.96705972839 | 2.96705972839 | -1.571 | 600.0 | 27.027026473513512 | not set | 300 | 10 |
| 1 | iiwa14_joint_2 | -2.09439510239 | 2.09439510239 | 1.571 | 600.0 | 27.027026473513512 | not set | 300 | 10 |
| 2 | iiwa14_joint_3 | -2.96705972839 | 2.96705972839 | 0.0 | 500.0 | 24.672186769721083 | not set | 300 | 10 |
| 3 | iiwa14_joint_4 | -2.09439510239 | 2.09439510239 | 1.376 | 400.0 | 22.067474708266914 | not set | 300 | 10 |
| 4 | iiwa14_joint_5 | -2.96705972839 | 2.96705972839 | 0.0 | 200.0 | 9.752538131173853 | not set | 300 | 10 |
| 5 | iiwa14_joint_6 | -2.09439510239 | 2.09439510239 | 1.485 | 200.0 | 9.147747263670984 | not set | 300 | 10 |
| 6 | iiwa14_joint_7 | -3.05432619099 | 3.05432619099 | 1.308 | 200.0 | 9.147747263670984 | not set | 300 | 10 |
| 7 | left_1_thumb_CMC_FE | -0.1745 | 1.9199 | 0.0 | 6.95 | 0.28676845 | 0.0032 | 3.3 | 11.84076833 |
| 8 | left_thumb_CMC_AA | -0.3491 | 0.1309 | 0.0 | 13.2 | 0.40845109 | 0.0032 | 3.3 | 11.84076833 |
| 9 | left_thumb_MCP_FE | -0.5236 | 1.3963 | 0.0 | 4.76 | 0.20394083 | 0.00265 | 1.864 | 16.07692878 |
| 10 | left_thumb_MCP_AA | -0.3491 | 0.3491 | 0.0 | 6.62 | 0.24044435 | 0.00265 | 1.864 | 16.07692878 |
| 11 | left_thumb_IP | 0 | 1.7453 | 0.0 | 0.9 | 0.04190723 | 0.0006 | 0.638 | 11.61831603 |
| 12 | left_2_index_MCP_FE | -0.17453293 | 1.5708 | 0.0 | 4.76 | 0.20859232 | 0.00265 | 1.864 | 16.07692878 |
| 13 | left_index_MCP_AA | -0.03491 | 0.03491 | 0.0 | 6.62 | 0.24595532 | 0.00265 | 1.864 | 16.07692878 |
| 14 | left_index_PIP | 0 | 1.7453 | 0.0 | 0.9 | 0.04243185 | 0.0006 | 0.638 | 11.61831603 |
| 15 | left_index_DIP | 0 | 1.3963 | 0.0 | 0.9 | 0.03504461 | 0.00042 | 0.189369 | 14.66594768 |
| 16 | left_3_middle_MCP_FE | -0.17453293 | 1.5708 | 0.0 | 4.76 | 0.2085923 | 0.00265 | 1.864 | 16.07692878 |
| 17 | left_middle_MCP_AA | -0.03491 | 0.03491 | 0.0 | 6.62 | 0.24595532 | 0.00265 | 1.864 | 16.07692878 |
| 18 | left_middle_PIP | 0 | 1.7453 | 0.0 | 0.9 | 0.04243185 | 0.0006 | 0.638 | 11.61831603 |
| 19 | left_middle_DIP | 0 | 1.3963 | 0.0 | 0.9 | 0.03504461 | 0.00042 | 0.189369 | 14.66594768 |
| 20 | left_4_ring_MCP_FE | -0.17453293 | 1.5708 | 0.0 | 4.76 | 0.20859226 | 0.00265 | 1.864 | 16.07692878 |
| 21 | left_ring_MCP_AA | -0.03491 | 0.03491 | 0.0 | 6.62 | 0.24595528 | 0.00265 | 1.864 | 16.07692878 |
| 22 | left_ring_PIP | 0 | 1.7453 | 0.0 | 0.9 | 0.04243183 | 0.0006 | 0.638 | 11.61831603 |
| 23 | left_ring_DIP | 0 | 1.3963 | 0.0 | 0.9 | 0.0350446 | 0.00042 | 0.189369 | 14.66594768 |
| 24 | left_5_pinky_CMC | 0 | 0.2618 | 0.0 | 1.38 | 0.02782345 | 0.00012 | 0.5285 | 35.07416159 |
| 25 | left_pinky_MCP_FE | -0.17453293 | 1.5708 | 0.0 | 4.76 | 0.20859229 | 0.00265 | 1.864 | 16.07692878 |
| 26 | left_pinky_MCP_AA | -0.03491 | 0.03491 | 0.0 | 6.62 | 0.24595528 | 0.00265 | 1.864 | 16.07692878 |
| 27 | left_pinky_PIP | 0 | 1.7453 | 0.0 | 0.9 | 0.04243183 | 0.0006 | 0.638 | 11.61831603 |
| 28 | left_pinky_DIP | 0 | 1.3963 | 0.0 | 0.9 | 0.0350446 | 0.00042 | 0.189369 | 14.66594768 |

Sources for the table:
- Limits, efforts and velocities: URDF `<limit>` tags.
- Gains, armature and default pose: `robots.py:166-220`.
- Wiring into Isaac Lab: `ImplicitActuatorCfg` at `play/utils/scene_utils.py:99-114`.

Actuator notes:
- **Actuator type:** Isaac Lab `ImplicitActuator`, i.e. PhysX joint drives on position targets. The drive applies `τ = Kp (q* − q) − Kd q̇`, integrated implicitly by PhysX each substep, and is clipped to the effort limit.
- **Effort and velocity limits:** none set in the actuator cfg. `hand_effort_limit`, `hand_velocity_limit` and `hand_friction` are `None` in `KUKA_SHARPA` (`robots.py:51-53`), so the limits imported from the URDF into USD apply (the last two table columns).
- **Joint friction:** not set, so 0. The table `HAND_JOINT_FRICTION` (`play/utils/scene_utils.py:48-59`) is defined but **never used**.
- **Arm armature:** not set, so the USD/Isaac default of 0.
- **Arm URDF damping:** the URDF has `<dynamics damping="0.5"/>` on the arm joints. It is superseded by the actuator damping, since the importer drive gains are 0 and the actuator then overwrites them.

Hand joint limits:
- All hand joints come from the "restricted" URDF.
- The default hand pose is all zeros. Several joints have lower limit 0 (PIP, DIP, IP, pinky_CMC), so at the default pose they sit on their lower limit.

### Reset joint state (`_randomize_robot_dof_state`, `reset_utils.py:204-224`)
- `sampled = lower + (upper − lower)·U(0,1)` per joint.
- `q = clamp(lerp(default, sampled, s), lower, upper)`, with `s = 0.1` for arm joints and `s = 0.1` for hand joints. This is a 10 % blend toward a uniformly random in-limit pose.
- `q̇ ~ U(−0.5, 0.5)` rad/s for every joint.
- Config: TRAIN uses `PreciseAssembly.yaml:95-97`. **EVAL sets all three to 0.0**, so the robot starts exactly at the default pose with zero velocity (`eval_isaacsim.py:78-80`).
- Joint limits used for normalisation and target clamping are `robot.data.joint_pos_limits` from Isaac Lab, i.e. the URDF limits above (`reset_utils.py:55-65`).

---

## 4. Action pipeline (`apply_action_pipeline`, `play/utils/action_utils.py:18-74`)

### Before the env
- The rl_games player takes `mu` (deterministic in eval, `eval_offline.py:139`).
- It applies `clamp(a, −1, 1)` and then `rescale_actions(low=−1, high=1)`, which is the identity (`rl_games/rl_games/algos_torch/players.py:91-92`, `clip_actions` defaults to True).
- The Isaac Lab `RlGamesVecEnvWrapper` clamps again to ±`clip_actions = 1.0` (`isaacsimenvs/cfg/train/PreciseAssemblySAPG.yaml:23`; the wrapper is built at `isaacsimenvs/utils/rlgames_utils.py:294`).
- **The env therefore receives `a ∈ [−1,1]^29` in canonical order.**

### Inside the env, once per policy step (`dt = step_dt = 0.01666666666 s`)
1. `a = a[:, _perm_canon_to_lab]`: reorder to Lab order.
2. **Action delay** (TRAIN only; EVAL `use_action_delay=False`, `eval_isaacsim.py:83`):
   - The queue has length `action_delay_max = 3` (`PreciseAssembly.yaml:124-125`).
   - At episode start (`episode_length_buf == 0 and successes == 0`) the queue is filled with the current action.
   - Each step: `roll(+1)`, `queue[0] = a`, then `a = queue[k]` with `k ~ randint{0,1,2}`, resampled per env per step. This is a 0–2 step delay.
3. **Arm (Lab cols 0..6), delta-position accumulator:**
   ```
   raw  = clamp(prev_targets_arm + dof_speed_scale * dt * a_arm, arm_lower, arm_upper)   # dof_speed_scale = 1.5  -> 0.025 rad per unit action
   arm  = clamp(0.1 * raw + 0.9 * prev_targets_arm, arm_lower, arm_upper)               # arm_moving_average = 0.1
   ```
   Unclamped, the net effect is `prev + 0.0025·a` rad per policy step (at most 0.15 rad/s target speed).
4. **Hand (Lab cols 7..28), absolute mapping:**
   ```
   raw  = hand_lower + 0.5 * (a_hand + 1) * (hand_upper - hand_lower)                    # a=-1 -> lower, a=+1 -> upper (no clamp on raw)
   hand = clamp(0.1 * raw + 0.9 * prev_targets_hand, hand_lower, hand_upper)             # hand_moving_average = 0.1
   ```
5. `_cur_targets = [arm, hand]` in Lab order, then `_prev_targets = _cur_targets.clone()`.
6. `_cur_targets` is sent as the joint position target in both physics substeps (`play_env.py:71-73`).

Settings: `PreciseAssembly.yaml:71-74`, `play_env_cfg.py:322-328`.

**Initial `_prev_targets` and `_cur_targets` at reset:** both are set to the reset joint positions `q` (`reset_utils.py:223-224`). In EVAL that is exactly the default pose: arm `(-1.571, 1.571, 0, 1.376, 0, 1.485, 1.308)`, hand all 0. The policy's first action is integrated from there.

**Random wrench on the peg** (`apply_wrench_dr`, `action_utils.py:77-130`; TRAIN only):
- Per-env probabilities `p_f, p_t ~ logU(0.001, 0.1)`, resampled at reset.
- Each step, with probability p: `F = N(0,1)^3 · m · 20` N and `τ = N(0,1)^3 · m · 2` N·m, with m = 0.0578. They are applied in the world frame for that policy step only.
- Applied only once the peg is "lifted" (latched once `0.05 + z − z_init > 0.15`, `reward_utils.py:17-19`), and not during the retract phase.
- EVAL: `force_scale = torque_scale = 0` (`eval_isaacsim.py:89-90`), so there is no wrench.

---

## 5. Observations (actor `obs_list`, 140-D)

- `obs_list` (`PreciseAssembly.yaml:66-68`) equals the dataclass default (`play_env_cfg.py:126-137`).
- Dimensions come from `OBS_FIELD_SIZES` (`obs_utils.py:41-60`).
- Assembly: `build_observations` (`obs_utils.py:304-422`), plus the goal-noise patch in `PreciseAssemblyEnv._get_observations` (`precise_assembly_env.py:804-815`).
- `history_len = 0`, so nothing is appended (`play_env_cfg.py:146`).
- Total: 29+29+29+3+4+4+15+12+12+3 = **140**. This matches the checkpoint: `running_mean_std.running_mean` has shape (140,), and the LSTM input is 172 = 140 + 32 SAPG extra-param (`pretrained_assembly/tight_insertion/model.pth`).

Conventions for the table below:
- The palm and fingertip positions are **env-local world-axis** vectors: world position minus env origin. Nothing is expressed in the palm frame.
- "obj" means the peg root **link frame**, which is the main-bar center. It is not the CoM.

| cols | field | dim | exact computation |
|---|---|---|---|
| 0–28 | `joint_pos` | 29 | Canonical order. **Normalised:** `2·(q − lower)/(upper − lower) − 1` with the URDF limits above. Lies in [−1,1] (`obs_utils.py:203-212`). |
| 29–57 | `joint_vel` | 29 | Canonical order. **Raw rad/s**, no scaling. TRAIN adds `N(0, 0.1)` per element per step (`obs_utils.py:407-410`, `PreciseAssembly.yaml:131`). EVAL std is 0. |
| 58–86 | `prev_action_targets` | 29 | `_prev_targets` permuted to canonical order. **Raw radians, not normalised.** At observation time this equals the target just written by this step's action. |
| 87–89 | `palm_pos` | 3 | Pose of body `iiwa14_link_7` (merged palm) plus the offset **(0.0, −0.02, 0.16) m expressed in the link_7 frame**: `p = p_link7 + R_link7·(0, −0.02, 0.16)`, minus env origin (`obs_utils.py:311-319`, `robots.py:155-157`). |
| 90–93 | `palm_rot` | 4 | `iiwa14_link_7` world orientation, **xyzw**. No offset rotation, no noise. |
| 94–97 | `object_rot` | 4 | Peg orientation, **xyzw**. TRAIN uses the delayed and noisy version (see below); EVAL uses the clean one. |
| 98–112 | `fingertip_pos_rel_palm` | 15 | For bodies `left_index_DP, left_middle_DP, left_ring_DP, left_thumb_DP, left_pinky_DP` (order: see note): `ft = p_DP + R_DP·(0.02, 0.002, 0.0)` (pad offset in each DP frame, `robots.py:165`), then `ft − env_origin − palm_pos` (palm centre above). World axes. Flattened `[ft0.xyz, ft1.xyz, …]`. |
| 113–124 | `keypoints_rel_palm` | 12 | 4 keypoints `kp_j = obj_pos + R_obj · o_j`, minus `palm_pos`. Uses the noisy and delayed peg pose in TRAIN. |
| 125–136 | `keypoints_rel_goal` | 12 | `kp_j(obj) − kp_j(goal)`, with the goal pose taken from GoalViz and the same offsets `o_j`. TRAIN uses the noisy peg pose. Then **minus the per-episode goal XY noise `n = (U(−0.002,0.002), U(−0.002,0.002), 0)`** from every keypoint (`precise_assembly_env.py:371-379, 806-812`, `PreciseAssembly.yaml:48`). **This noise is NOT disabled in EVAL.** `goal_yaw_obs_noise_deg = 0.0`, so there is no yaw noise. |
| 137–139 | `object_scales` | 3 | `(6.25, 0.75, 0.5) × multiplier(1,1,1)`, i.e. **(6.25, 0.75, 0.5)** constant. |

**Keypoint offsets for the observation** (`reset_utils.py:73-80`, `obs_utils.py:31-36, 348`):
- Formula: `o_j = corner_j ⊙ object_scale · object_base_size · keypoint_scale · 0.5`, using `object_base_size = 0.04` and `keypoint_scale = 1.5` (`PreciseAssembly.yaml:78-79`).
- That gives half-extents **(0.1875, 0.0225, 0.015) m**.
- Corners: `(+1,+1,+1), (+1,+1,−1), (−1,−1,+1), (−1,−1,−1)`, in that order. The 4 keypoints are emitted in this order, each as xyz.

**Note on fingertip order:** `_fingertip_body_ids = robot.find_bodies("left_(index|middle|ring|thumb|pinky)_DP")` (`reset_utils.py:32`) returns bodies in Isaac Lab body order, not in the order of the regex.
- With breadth-first link ordering, the DP depths below the merged palm are 4 for index, middle and ring, and 5 for thumb and pinky. That gives **index, middle, ring, thumb, pinky**, which matches `fingertip_link_names` (`robots.py:160-163`).
- This was inferred, not checked at runtime. Confirm it once with `env.robot.data.body_names`.

**Domain randomisation and delay** (`obs_utils.py:283-301, 341-346, 415-420`):
- **Object state delay and noise.** TRAIN: `use_object_state_delay_noise = true`. EVAL: off.
  - A 13-D state `[pos, quat_wxyz, linvel, angvel]` goes into a queue of length `object_state_delay_max = 10`. The queue is flushed at episode start. Each step `k ~ randint{0..9}` is drawn per env.
  - `pos += N(0, 0.01)` per axis.
  - `quat = q_noise ⊗ quat`, where `q_noise` is a rotation about a random unit axis by `U(−5°, 5°)`.
  - This noisy pose feeds `object_rot`, `keypoints_rel_palm` and `keypoints_rel_goal`. Config: `PreciseAssembly.yaml:126-129`.
- **Observation delay.** TRAIN: `use_obs_delay = true`, `obs_delay_max = 3`. EVAL: off.
  - The **entire 140-D policy vector** (every field, including joint_pos and prev targets) goes into a queue of length 3, flushed at episode start. It is resampled each step with `k ~ randint{0,1,2}`.
  - This is applied after the object noise and before clamping (`PreciseAssembly.yaml:122-123`).
- **Order of operations:**
  1. Assemble the 140-D vector.
  2. Apply the observation delay.
  3. `clamp(±10)` (`clamp_abs_observations = 10.0`, `PreciseAssembly.yaml:69`).
  4. Subtract the goal noise from cols 125–136.
  5. `clamp(±10)` again.
  6. The rl_games wrapper applies `clip_observations = 10` (`PreciseAssemblySAPG.yaml:22`).
- **Policy-side input** (not env, but needed for the port):
  - rl_games normalises the observation with the running mean and variance stored in the checkpoint, then clamps to ±5.
  - SAPG appends a block-id column. `rl_games/rl_games/common/player.py:92-95` sets it to `linspace(50, 0, num_envs)`.
  - The network maps that column to `extra_params[idx]` (32-D) by exact match against `[50, 40, 30, 20, 10, 0]` (`network_builder.py:319-321`). Values that do not match exactly fall to index 0.
  - In practice almost every env uses row 0 (block id 50.0, the "leader"). `deployment/rl_player.py:101` and `superdex_eval/policy.py:24` also use 50.0.
  - The policy is an LSTM(1024, layer-norm, before the MLP), and its state is zeroed when an episode ends.

---

## 6. Goals, success, termination

### Goal sequence (`goal_mode = "preInsertAndFinal"`, `PreciseAssembly.yaml:45`)
- `insert_pose_rel_receptive = make_pre_insert_sequence(_PEG_INSERT_POSE)`, with direction (0, 0, −1) and offset 0.05 m (`evaluation/problems/__init__.py:19-41`, `evaluation/problems/peg/problems.py:21-24, 89-94`).
- Goals in the hole frame, as xyzw, converted to wxyz at `precise_assembly_env.py:114-118`:
  - goal 0, **pre-insert**: pos (0, 0, **0.186**), quat xyzw (0, −0.70710678, 0, 0.70710678), which is wxyz (0.70710678, 0, −0.70710678, 0)
  - goal 1, **final**: pos (0, 0, **0.136**), same quat.
- The quat is a rotation of −90° about +Y. It sends the peg's body +X to world **+Z**, body +Y to world +Y, and body +Z to world −X.
  - So the L-tab (at body +X) is on top, and the bar's −X end goes down into the hole.
  - The comment in `problems.py:19-20` says "+X pointing down"; the math says +X points up.
  - The peg's 0.02 m thickness lies along world x (slot 0.021) and its 0.03 m width along world y (slot 0.031): **0.5 mm clearance per side**.
  - At the final pose the bar tip is at z = 0.136 − 0.125 = 0.011, which is 1 mm above the floor (0.010), so the insertion depth is about 49 mm. At pre-insert the tip is at 0.061, which is 1 mm above the wall tops (0.060).
- World (env-local) goal: `pos = hole_pos + R_hole·p_rel` and `quat = q_hole ⊗ q_rel`. `q_hole` is identity (`precise_assembly_env.py:456-467`).
- Number of goals: `env_max_goals = 2`. With `random_goal_fraction = 0`, `max_consecutive_successes` is forced to 2 (`precise_assembly_env.py:286-292`; the YAML's 2 agrees).
- The current goal index is `successes % 2`.
- The first goal is written at reset (`precise_assembly_env.py:420-421`). The generic random goal that PlayEnv writes during reset is overwritten.

### Success test (`compute_intermediate_values`, `obs_utils.py:220-275`; `_keypoint_success_tolerance_m`, `precise_assembly_env.py:529-567`)
- Uses **fixed-size** keypoints, because `fixed_size_keypoint_reward: true`. These are not the observation keypoints.
  - `o_j = corner_j ⊙ fixed_size · keypoint_scale / 2`, with `fixed_size = (0.141, 0.03025, 0.0271)` (`reset_utils.py:82-86`, `PreciseAssembly.yaml:80-81`).
  - Half-extents: **(0.10575, 0.0226875, 0.020325) m**, with the same 4 corners.
  - The peg pose here is the true pose, not the noisy one.
- `d = max_j ||kp_j(obj) − kp_j(goal)||`.
- `near_goal = d ≤ insertion_success_tolerance · keypoint_scale = 0.01 · 1.5 = 0.015 m`.
  - The 0.01 is `default_insertion_success_tolerance("tight_insertion")` (`evaluation/problems/__init__.py:177-192`; YAML `null` at `:54`).
  - Both goals use the same tolerance. The curriculum tolerance applies only to random-goal envs, and there are none.
- `near_goal_steps`:
  - TRAIN: `force_consecutive_near_goal_steps = false`, so the counter is a **cumulative** count of near-goal steps since the current goal was set (`reward_utils.py:71-76`, `PreciseAssembly.yaml:116`).
  - **EVAL: `force_consecutive = True`** (`eval_isaacsim.py:316`), so the steps must be **consecutive**.
  - Success when `near_goal_steps ≥ success_steps = 10` (`PreciseAssembly.yaml:114`).
- On success (`precise_assembly_env.py:597-647`):
  - `successes += 1`, capped at 2.
  - `episode_length_buf = 0`.
  - If `successes < 2`: clear the trackers (`near_goal_steps = 0`) and write the next goal.
- **Retract phase** (`enable_retract: true`, `PreciseAssembly.yaml:55-59`):
  - When `successes` reaches 2, the env enters `retract_phase`. Further successes are masked and the goal stays at the final pose.
  - `retract_succeeded` becomes true when both of these hold: `d ≤ retract_success_tolerance · 1.5 = 0.005·1.5 = 0.0075 m`, and the mean distance from the 5 fingertip **body origins** to the peg root is **> 0.1 m**. Here `fingertip_distance_from_pad = False`, so no pad offset (`obs_utils.py:233-243`).
  - EVAL also passes `retract_success_tolerance = 0.005` (`eval_offline.py:287`).

### Termination (`precise_assembly_env.py:649-683`)
- `fall`: peg root z (env-local) < **0.1 m**.
- `max_successes`: `retract_succeeded`. With retract enabled, reaching 2 subgoals alone does **not** end the episode.
- `hand_far`: max distance from fingertip body origin to the peg root > **1.5 m**, ignored during the retract phase.
- `dropped`: off (`enable_dropped_on_table_term = False`, `precise_assembly_env_cfg.py:81`).
- `timeout` (truncation): `episode_length_buf ≥ 601`, counted since the last subgoal success.
- On any done, the env auto-resets. The full reset order is:
  1. robot DOF
  2. table
  3. peg
  4. random goal
  5. queues cleared
  6. hole pose and goal noise
  7. retract flags cleared
  8. goal 0 written

  Steps 1–5 are `reset_utils.py:401-439`; steps 6–8 are `precise_assembly_env.py:297-421`.

### Offline success metric (`evaluation/eval_offline.py:52-171`)
- Setup: 1024 envs, deterministic policy, at most 2500 policy steps (`:276-283`).
- **Only each env's first episode is scored.**
- When an env's first `done` fires (terminated or truncated) at loop step `s`, the script records:
  - `first_len = s + 1`: total policy steps since `env.reset()`, not reset by subgoal successes.
  - `first_full = _prev_episode_successes ≥ 2`: both pre-insert and final were reached. Retract success is **not required**; it is reported separately as `retract_rate`.
- **Valid trials:** `done_once` and `first_len ≥ 100` (`--min-episode-steps 100`, `:157-160, 281`).
  - First episodes shorter than 100 steps are dropped as "unstable inits". In practice that is a peg that fell off the table (`fall`) early.
  - Envs that never finish within 2500 steps are also excluded.
- `success_rate = mean(first_full[valid])`; `mean_goal_ratio = mean(successes/2)`.
- EVAL overrides (`eval_isaacsim.py:74-91, 305-327`):
  - set to zero or off: reset joint noise, table z noise, obs/action/object-state delay and noise, joint-velocity noise, force/torque
  - `force_consecutive_near_goal_steps = True`
  - `random_goal_fraction = 0`
  - **kept:** peg position and orientation noise, hole XY randomisation, and the 2 mm goal-XY observation noise
  - `sdf = False` only selects the PhysX overrides, and those equal the YAML values already.

---

## 7. `PreciseAssemblyEnv` vs `PlayEnv`

1. **`_configure_problem`** (`precise_assembly_env.py:203-292`): object/receptive URDF and object scale come from the problem registry and override the cfg. It also sets `max_consecutive_successes = 2` and resolves `insertion_success_tolerance = 0.01`.
2. **Scene** (`precise_assembly/scene_utils.py`): a single-USD `UsdFileCfg` spawn, plus a kinematic **Hole** rigid body. There are no procedural handle objects. The object scale is constant per env.
3. **Sim cfg** (`precise_assembly_env_cfg.py:86-107`, mirrored in YAML `:9-22`):
   - TGS solver.
   - Position iterations min 1 / max 192, velocity iterations min 0 / max 1. Play uses 8/8 and 0/0.
   - `bounce_threshold_velocity` 0.02 (Play 0.2).
   - `friction_offset_threshold` 0.01 (Play 0.04).
   - `friction_correlation_distance` 0.0005 (Play 0.025).
   - Larger GPU buffers.
4. **Reset** (`_reset_idx` → `_reset_peg_episode`): after the Play reset it places the hole, samples the per-episode goal XY observation noise, clears the retract flags, and writes the hole-frame goal 0. The peg pose is unchanged from Play's reset.
5. **Goals:** a fixed hole-frame sequence (`_write_goal_pose`) instead of Play's delta/absolute random goals.
6. **Success tolerance:** a fixed 0.01·1.5 m per insertion goal (`_keypoint_success_tolerance_m`) instead of the curriculum tolerance. Play YAML values `success_tolerance = 0.075` and `target 0.01` only affect random-goal envs, and there are none.
7. **`_get_dones`** (`:597-683`): adds the retract phase, caps successes at 2, terminates on retract success instead of max successes, and gates `hand_far` by the retract phase. It also only advances goals while `successes < 2`. Play resamples a goal on every success (`termination_utils.py:39-72`).
8. **`_get_rewards`** (`:685-753`): masks lift rewards to random-goal envs only, so they are always off here. In the retract phase the reward becomes the action penalty plus the retract reward. This does not affect the port.
9. **`_wrench_dr_active_mask`** (`:588-595`): no random wrench during the retract phase.
10. **`_get_observations`** (`:804-815`): subtracts the goal XY observation noise from `keypoints_rel_goal` and re-clamps.
11. **Tolerance curriculum hooks** (`:569-586`): the curriculum is never eligible with `random_goal_fraction = 0`. It runs on `_prev_episode_successes` means, but its tolerance is unused here.

---

## 8. Most likely to break a sim-to-sim port (Isaac values)

1. **Collision geometry.**
   - The peg and hole are pure **box primitives** (2 and 5 boxes) with **0.5 mm per-side clearance**.
   - Robot meshes use Isaac Lab's default **convex-hull** approximation; `collider_type` is not set in the repo. Use the same convex hulls in SuperDex.
   - No `<sdf>` tags exist in these URDFs, so **no SDF collision** is used (the `_apply_urdf_sdf_collision_markers` path is a no-op).
2. **Contact offset 0.002 m and rest offset 0.0 m** on every baked shape. With 0.5 mm clearance, a different contact margin or skin (for example MuJoCo `margin`) changes whether the peg fits.
3. **Solver.** PhysX TGS at dt 0.00833 s with 2 substeps per policy step.
   - Scene position iterations clamp to [1, 192] and velocity iterations to [0, 1].
   - Articulation: 8 position / 0 velocity iterations. Peg and hole bodies: 4 / 0. Table: not set (PhysX default).
   - `bounce_threshold 0.02`, `friction_offset_threshold 0.01`, `friction_correlation_distance 0.0005`.
   - Not set in repo (Isaac Lab/PhysX defaults): `enable_ccd`, `enable_stabilization`, and the friction model (patch friction).
4. **Friction.** Fingertip DP bodies 1.5, everything else 0.5, restitution 0, combine mode PhysX default (average). The effective fingertip–peg μ of about 1.0 is what holds a 57.8 g peg.
5. **Robot gravity is OFF.** With gravity on and the same PD gains, the arm will sag. Also: implicit PD with the gains in the table, URDF effort limits (arm 300 Nm, hand 0.19–3.3 Nm), hand armature as listed, and **zero joint friction**.
6. **Peg mass and inertia** (0.0578 kg, off-diagonal ixy, CoM offset from the link origin). Observations use the **link origin**, which is the main-bar center, not the CoM.
7. **Kinematic hole and table.** Their poses are rewritten each reset. The hole is in body space with its origin at the base-plate bottom, placed on the table top at 0.53 m. Its position is randomised independently of the peg, and the peg starts at uniform SO(3) about 0.10 m above the table, so the hole and table can interpenetrate at spawn. `max_depenetration_velocity = 1000` on the peg and robot resolves this violently in Isaac; that, plus `fall`, is what the 100-step filter removes.
8. **Observation conventions.**
   - Quaternions are xyzw in the observation and wxyz inside Isaac.
   - `joint_pos` is normalised to [−1,1]; `joint_vel` and `prev_action_targets` are raw (rad/s and rad).
   - Palm centre offset (0, −0.02, 0.16) in the link_7 frame; fingertip pad offset (0.02, 0.002, 0) in each DP frame.
   - Fingertip order index, middle, ring, thumb, pinky.
   - Keypoints are on the object scale, not the true peg size.
   - Goal XY noise of ±2 mm is present even in eval.
9. **Action semantics.** The arm is a delta accumulator (`+0.025·a` rad, then a 0.1 EMA). The hand is absolute in [lower, upper] with a 0.1 EMA. Targets are clamped to the URDF limits. `_prev_targets` is initialised to the reset `q`.
10. **Timing.** The policy runs at 60 Hz with 2 substeps holding the same target. The timeout is 601 steps per subgoal, and the counter resets on each success.
11. **Body merging.** `merge_fixed_joints=True`, so palm = `iiwa14_link_7` (with the hand base collision merged in) and the fingertips are `*_DP` (with elastomer and fingertip merged in). If SuperDex keeps those as separate bodies, read poses from the equivalent frames: link_7 and DP. The URDF fixed transforms are unchanged, so frame positions are identical.
12. **Unverified Isaac-side behaviour.**
    - After an auto-reset inside `step()`, Isaac Lab does not call `sim.forward()` before `_get_observations`. Palm and fingertip body poses in that one observation may be stale, but the initial `env.reset()` does call `forward()`. Offline eval scores only first episodes, so this matters only for multi-episode runs.
    - Not verifiable without Isaac Lab installed.
