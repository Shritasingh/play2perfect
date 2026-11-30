#!/bin/bash
# GIFs (1200 px and 960 px wide) next to each compare_env*.mp4 given; skips ones already made.
#   bash scripts/history_experiment/make_gifs.sh renders/cases/*/compare_env*.mp4
set -euo pipefail
FF=$(/home/pdjadhav/16831/play2perfect/.venv_isaacsim/bin/python -c "import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())")
for f in "$@"; do
  for w in 1200 960; do
    g="${f%.mp4}_${w}.gif"
    [ -s "$g" ] && { echo "have $g"; continue; }
    "$FF" -loglevel error -y -i "$f" -filter_complex \
      "fps=20,scale=$w:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=192:stats_mode=diff[p];[b][p]paletteuse=dither=sierra2_4a:diff_mode=rectangle" \
      -loop 0 "$g"
    echo "$g $(du -h "$g" | cut -f1)"
  done
done
