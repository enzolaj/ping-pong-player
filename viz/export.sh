#!/usr/bin/env bash
# ./export.sh fill_in.py FillIn 0.72  ->  figures/FillIn.mp4 + FillIn.png (poster at clock 0.72)
set -euo pipefail
cd "$(dirname "$0")"
file=$1; scene=$2; poster_t=${3:-}
manim=~/.venvs/manim/bin/manim
mkdir -p figures

"$manim" -qh --media_dir media "$file" "$scene"
raw=$(ls -t media/videos/"${file%.py}"/*/"$scene".mp4 | head -1)
# yuv420p: plays in every browser; faststart: starts before fully loaded
ffmpeg -y -loglevel error -i "$raw" -an -c:v libx264 -crf 24 -preset slow -pix_fmt yuv420p \
       -movflags +faststart figures/"$scene".mp4

if [ -n "$poster_t" ]; then
    FIGURE_STILL=1 FIGURE_STILL_T=$poster_t "$manim" -qh -s --media_dir media "$file" "$scene"
    cp "$(ls -t media/images/"${file%.py}"/*.png | head -1)" figures/"$scene".png
fi
ls -lh figures/"$scene".*
