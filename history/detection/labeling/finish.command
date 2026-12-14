#!/bin/bash
# double-click this file: it waits until the first run has outlined all the videos, stops it,
# cleans the frames, makes the check frames again and does the final, long training
cd "$(dirname "$0")"
export PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
source .venv/bin/activate

# keep the mac working even with the lid closed, until this ends (asks for the mac password once)
echo "enter your mac password so it keeps working with the lid closed:"
sudo pmset -a disablesleep 1 || exit 1
while true; do sudo -n true; sleep 60; done 2>/dev/null &   # keeps the password valid until the end
KEEP=$!
trap 'kill $KEEP 2>/dev/null; sudo -n pmset -a disablesleep 0; trap - EXIT; exit' EXIT HUP INT TERM   # sleep goes back to normal when it ends or is stopped

# wait for the first run to finish the videos (it prints "after 14 of 14", or stops adding videos, or starts its final training)
while pgrep -f "python bottle_seg.py" >/dev/null && ! tr '\r' '\n' < log.txt | grep -qE "after 14 of 14|no need for more videos|name=final"; do
    echo "$(date +%H:%M) waiting for the first run: $(tr '\r' '\n' < log.txt | grep -E ' done,|^after ' | tail -1)"
    sleep 60
done
pkill -f "python bottle_seg.py"
sleep 15
echo "the first run is stopped, starting the cleaning and the final training"

set -o pipefail
if caffeinate -is python finish.py 2>&1 | tee finish_log.txt; then  # caffeinate keeps the mac awake while it runs
    echo "finished. the trained model is bottle_seg.pt, the log is finish_log.txt"
else
    echo "stopped with an error, see finish_log.txt"
fi
read -p "press enter to close"
