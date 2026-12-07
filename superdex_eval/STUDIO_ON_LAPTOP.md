# Task: view SuperDex zero-shot episodes in SuperDex Studio (Ubuntu 22.04 laptop)

You are a Claude Code session on the user's Ubuntu 22.04 laptop. The goal is to show
recorded robot episodes **in SuperDex's own GUI (SuperDex Studio)** and help the user
screen-record them for slides. The user needs footage that visibly comes from SuperDex.
Earlier GIFs were drawn with matplotlib and do not look like SuperDex.

## Background (what was already done on the cluster)

- Three peg-insertion policies (`tight_insertion` task from the play2perfect repo),
  trained in Isaac Lab, were evaluated **zero-shot** in the SuperDex simulator (v1.1.0,
  CPU physics), 200 episodes per condition:
  - **Released**: the authors' checkpoint.
  - **LSTM-32**: a longer-memory recurrent variant.
  - **History-12**: a variant whose observation includes the last 12 steps.
- Nominal-condition success: Released 17%, LSTM-32 18%, History-12 61%.
  In Isaac all three reach about 98%.
- Six episodes were re-run and saved as SuperDex episode recordings (`.rrd`), written by
  SuperDex's own recorder (`superdex.recorder.PhysicsRecorder`). Each recording is
  self-contained: link and object meshes, poses at every 60 Hz policy step, physics state,
  coordinate space `FLU`, `units_per_meter = 1.0`. The episode properties hold the policy,
  checkpoint, seed and condition.

| File | Policy | Seed | Outcome |
|---|---|---|---|
| `released_nominal_seed1031.rrd` | Released | 1031 | reaches pre-insert, times out at 12.8 s |
| `bptt32_nominal_seed1031.rrd` | LSTM-32 | 1031 | reaches pre-insert, peg tilted, times out at 13.0 s |
| `hist12_nominal_seed1031.rrd` | History-12 | 1031 | **inserted in 4.0 s** |
| `released_nominal_seed1001.rrd` | Released | 1001 | times out at 13.6 s |
| `bptt32_nominal_seed1001.rrd` | LSTM-32 | 1001 | times out at 13.0 s |
| `hist12_nominal_seed1001.rrd` | History-12 | 1001 | **inserted in 4.4 s** |

## Step 1: Install SuperDex 1.1.0 (Python 3.12 required; Ubuntu 22.04 ships 3.10)

```bash
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv ~/superdex_venv --python 3.12
source ~/superdex_venv/bin/activate
uv pip install superdex==1.1.0
superdex-studio --help      # should print the usage text
```

- The cluster used the manylinux_2_28 x86_64 wheels; Ubuntu 22.04 has glibc 2.35, so they
  should install.
- If `superdex==1.1.0` is not on the package index, check the repo README at
  https://github.com/facebookresearch/project_superdex for install instructions. Use
  version 1.1.0 to match the recordings (schema version 1.1).

## Step 2: Copy the recordings from the cluster

The user connects to the cluster through gcloud IAP. Run this on the laptop:

```bash
gcloud compute scp --recurse \
  "pdjadhav@orchard-login-001:/home/pdjadhav/16831/superdex_vis/rrd" ~/superdex_rrd \
  --tunnel-through-iap
ls -la ~/superdex_rrd/*.rrd
```

## Step 3: Check a recording before opening Studio

```bash
source ~/superdex_venv/bin/activate
python - <<'EOF'
import glob, superdex.recorder as r
for p in sorted(glob.glob('/home/' + __import__('getpass').getuser() + '/superdex_rrd/*.rrd')):
    e = r.EpisodeReader(p)
    print(p.split('/')[-1], e.read_static_value('superdex.episode.coordinate_space'),
          e.read_static_value('superdex.episode.units_per_meter'))
EOF
```

Each file should print `FLU 1.0`.

## Step 4: Open the recordings in SuperDex Studio

```bash
superdex-studio
```

1. Open a recording through Studio's file menu; its dialog has an
   "RRD recording (*.rrd)" filter.
   - Studio also has a session-recording option, "Select one existing .rrd recording
     for this Studio session".
   - Explore the menus to find the playback controls.
2. Start with `hist12_nominal_seed1031.rrd`: a successful 4-second insertion.
3. Then compare with `released_nominal_seed1031.rrd`, which stalls above the hole.

Quick non-interactive check that Studio can load the file at all (needs the laptop's display):

```bash
superdex-studio --screenshot /tmp/hist12.png --open ~/superdex_rrd/hist12_nominal_seed1031.rrd --size 1600x900
```

## Step 5: Record video for the slides

- Use GNOME's built-in recorder (Ctrl+Shift+Alt+R), or OBS:
  `sudo apt install obs-studio`.
- Record each of the three seed-1031 episodes with the same camera angle, so they can be
  placed side by side.
- Optional, to tile three videos into one with ffmpeg:
  ```bash
  ffmpeg -i released.mp4 -i bptt32.mp4 -i hist12.mp4 -filter_complex hstack=inputs=3 side_by_side.mp4
  ```

## If Studio cannot play the recordings back

Report exactly what Studio shows: the error text, or an empty scene. Then pick one of these:

- **A. Plain Rerun viewer (third-party).** This shows the same SuperDex recording, but not
  in the SuperDex app, so it is weaker evidence.
  ```bash
  uv pip install rerun-sdk==0.33.0
  rerun ~/superdex_rrd/hist12_nominal_seed1031.rrd
  ```
  The `rerun-sdk` version must match the one bundled with SuperDex. Check it with
  `python -c "import rerun; print(rerun.__version__)"` inside the venv; if `rerun` is
  already installed there, use the venv's own `rerun` command.
- **B. Run the policy live on the laptop in SuperDex's viewer.**
  1. Get the code:
     ```bash
     git clone -b superdex-zero-shot git@github.com:Shritasingh/play2perfect.git
     ```
     The robot URDF is in the repo under `assets/urdf/kuka_sharpa_description/`.
  2. Install `torch` (the CPU build is fine) into the venv.
  3. Copy the checkpoints (git-ignored, about 950 MB in total) from the cluster:
     - Released: `/home/pdjadhav/16831/play2perfect/pretrained_assembly/tight_insertion/model.pth`
     - LSTM-32: `/home/pdjadhav/16831/p2p_backup/0_bptt32_tight_insertion_s42_long/final_model.pth`
     - History-12: `/home/pdjadhav/16831/p2p_backup/0_hist12_tight_insertion_s42_long/final_model.pth`
  4. Record locally:
     ```bash
     python superdex_eval/record_episode.py --ckpt <ckpt> --seed 1031 --cond nominal --threads 2 --out x.gif --rrd ~/superdex_rrd_local
     ```
     Use `--threads 2`: physics results depend on the thread count, and the eval used 2.
  5. To watch it live, add SuperDex's Polyscope viewer to the loop. In
     `superdex.physics.viewer` (`Viewer`, `ViewerCfg`):
     - call `viewer.set_scene(env.scene)` once;
     - call `viewer.render()` after each `env.step(...)`.

     That is not implemented yet. Add it as a `--viewer` flag in
     `superdex_eval/record_episode.py`.

## Constraints

- Don't change the policies or the physics settings in `superdex_eval/env.py`. The point
  is to show the same zero-shot episodes that were evaluated.
- The eval results (success rates) come from the cluster run. These recordings illustrate
  them; they are not a new evaluation.
