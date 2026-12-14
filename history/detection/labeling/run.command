#!/bin/bash
# double-click this file: the first time it installs everything, then it runs the whole pipeline
cd "$(dirname "$0")"
export PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1

if [ ! -x .venv/bin/python ]; then
    echo "first run: installing python, ultralytics and ffmpeg (a few minutes)..."
    if ! command -v uv >/dev/null && [ ! -x "$HOME/.local/bin/uv" ]; then
        curl -LsSf https://astral.sh/uv/install.sh | sh
    fi
    UV=$(command -v uv || echo "$HOME/.local/bin/uv")
    "$UV" venv --seed --python 3.12 .venv || exit 1
    "$UV" pip install --python .venv/bin/python ultralytics==8.4.190 imageio-ffmpeg ipykernel || exit 1
    ln -sf "$(.venv/bin/python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')" .venv/bin/ffmpeg
    .venv/bin/python -m ipykernel install --user --name bottle_flips --display-name "bottle_flips"
fi
source .venv/bin/activate

# move the videos chrome downloaded from the drive
for f in 20261106_102641.mp4 20261106_102907.mp4 20261106_103221.mp4 20261106_103603.mp4 \
         20261106_104021.mp4 20261106_104445.mp4 20261109_005220.mp4 20261109_005708.mp4 \
         20261109_010113.mp4 20261109_010418.mp4 "botte flip ido 1.mp4" "botte flip ido 2.mp4" \
         IMG_8682.MOV IMG_8683.MOV; do
    [ -f "$HOME/Downloads/$f" ] && mv "$HOME/Downloads/$f" videos/
    [ -f "videos/$f" ] || echo "missing video: $f"
done
[ -f "$HOME/Downloads/bottle_flip.mp4" ] && mv "$HOME/Downloads/bottle_flip.mp4" new_videos/flip.mp4
echo "videos: $(ls videos | wc -l) of 14"
if [ "$(ls videos | wc -l)" -lt 14 ]; then
    read -p "some videos are missing. press enter to continue anyway, or close this window and run again later"
fi

# keep the mac working even with the lid closed, until the run ends (asks for the mac password once)
echo "enter your mac password so it keeps working with the lid closed:"
sudo pmset -a disablesleep 1 || exit 1
while true; do sudo -n true; sleep 60; done 2>/dev/null &   # keeps the password valid until the end
KEEP=$!
trap 'kill $KEEP 2>/dev/null; sudo -n pmset -a disablesleep 0; trap - EXIT; exit' EXIT HUP INT TERM   # sleep goes back to normal when it ends or is stopped

rm -rf data cut.mp4  # start the labels from scratch every run
set -o pipefail
if caffeinate -is python bottle_seg.py 2>&1 | tee log.txt; then  # caffeinate keeps the mac awake while it runs
    echo "finished. the trained model is bottle_seg.pt, the log is log.txt"
else
    echo "stopped with an error, see log.txt"
fi
read -p "press enter to close"
