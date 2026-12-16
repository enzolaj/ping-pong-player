#!/usr/bin/env bash
# Builds the website's demo videos from the raw recordings (not in the repo: phone clips and screencasts).
#   docs/media/demo_synced.mp4       phone video (top) + flight_test overlay (bottom) of the same throw,
#                                    real time, then replayed at half speed
#   docs/media/demo_compilation.mp4  other blocked throws, clean and overlay views mixed
#
# Sync: IMG_3902 (phone, recorded 22:37:22) is the last throw of the 22:35:45 screencast. The phone and
# laptop clocks disagree by ~14 s, so the offset comes from two events seen in both: the table bounce
# (phone 0.33 s, screencast 111.12 s) and the ball meeting the gripper (0.90 s, 111.70 s) -> 110.8 s.
set -e
CLEAN_SYNC=~/Downloads/IMG_3902.mov
CLEAN_OTHER=~/Downloads/IMG_3895.mov
OVERLAY_2235="$HOME/Videos/Screencasts/Screencast from 2026-12-14 22-35-45.mp4"
OVERLAY_2322="$HOME/Videos/Screencasts/Screencast from 2026-12-14 23-22-12.mp4"
OLD_COMPILATION=docs/media/pipeline_throws.mp4
SYNC_OFFSET_S=110.8
SYNC_LENGTH_S=2.95
SLOW_START_S=0.2      # replayed part of the phone clip: release to just after the block
SLOW_LENGTH_S=1.3
ENCODE="-c:v libx264 -crf 23 -preset slow -pix_fmt yuv420p -movflags +faststart -an"
LABEL="drawtext=fontcolor=white:fontsize=26:box=1:boxcolor=black@0.55:boxborderw=8:x=16:y=16:text"

# 1. synced clip: phone 1280x720 over overlay 1280x410
ffmpeg -y -loglevel error \
  -i "$CLEAN_SYNC" -ss "$SYNC_OFFSET_S" -t "$SYNC_LENGTH_S" -i "$OVERLAY_2235" \
  -filter_complex "
    [0:v]trim=0:$SYNC_LENGTH_S,setpts=PTS-STARTPTS,fps=30,scale=1280:720,split[clean_a][clean_b];
    [1:v]setpts=PTS-STARTPTS,fps=30,scale=1280:410,split[over_a][over_b];
    [clean_a][over_a]vstack,$LABEL='real time'[real];
    [clean_b]trim=$SLOW_START_S:$(echo "$SLOW_START_S + $SLOW_LENGTH_S" | bc),setpts=2*(PTS-STARTPTS)[clean_slow];
    [over_b]trim=$SLOW_START_S:$(echo "$SLOW_START_S + $SLOW_LENGTH_S" | bc),setpts=2*(PTS-STARTPTS)[over_slow];
    [clean_slow][over_slow]vstack,fps=30,$LABEL='half speed'[slow];
    [real][slow]concat=n=2:v=1:a=0[out]" \
  -map "[out]" $ENCODE docs/media/demo_synced.mp4

# 2. compilation on a 1280x720 canvas: (source, start s, length s)
SEGMENTS=(
  "$CLEAN_OTHER|0.0|2.2"
  "$OVERLAY_2322|59.0|1.9"
  "$OLD_COMPILATION|4.2|2.0"
  "$OVERLAY_2322|114.8|1.8"
  "$OLD_COMPILATION|17.0|2.3"
)
parts=()
for i in "${!SEGMENTS[@]}"; do
  IFS='|' read -r source start length <<< "${SEGMENTS[$i]}"
  part=$(mktemp --suffix=.mp4)
  ffmpeg -y -loglevel error -ss "$start" -t "$length" -i "$source" \
    -vf "fps=30,scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2:color=0x111111,setsar=1" \
    $ENCODE "$part"
  parts+=("$part")
done
list=$(mktemp --suffix=.txt)
for part in "${parts[@]}"; do echo "file '$part'" >> "$list"; done
ffmpeg -y -loglevel error -f concat -safe 0 -i "$list" -c copy docs/media/demo_compilation.mp4
rm -f "${parts[@]}" "$list"
ls -la docs/media/demo_synced.mp4 docs/media/demo_compilation.mp4
