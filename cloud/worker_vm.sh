#!/usr/bin/env bash
# Runs on a rented cloud VM (Ubuntu 24.04) as a production worker.
#
#   cloud/worker_vm.sh setup                 install uv, sync the venv, make the tunnel key
#   cloud/worker_vm.sh start LABEL [N] [P]   tunnel + N worker instances (default 1); P fixes the
#                                            encode processes of each (default: neve.hw picks
#                                            processes and strategy per unit from the machine)
#   cloud/worker_vm.sh mux [K]               spread the tunnel over K SSH connections
#   cloud/worker_vm.sh stop
#   cloud/worker_vm.sh idle-off             power off after ~30 min with no unit in work and
#                                            load < 1 (GCP: billing stops; Azure needs a deallocate)
#
# The dispatcher only listens on 127.0.0.1 of the staging host, so the VM reaches it
# through an SSH tunnel with its own key. That key is installed on the staging host
# restricted to "port forwarding to 127.0.0.1:8765, nothing else". The worker token is
# read from ~/neve/token (mode 600). Code lives in ~/neve, scratch in ~/work.
# Set NEVE_TUNNEL_HOST (user@host of the staging host) before "start".
set -euo pipefail
export PATH=$HOME/.local/bin:$PATH
export UV_PROJECT_ENVIRONMENT=$HOME/venv NEVE_DATA=$HOME/neve-data
cd ~/neve

case "${1:-}" in
setup)
  command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
  uv sync -q --frozen --extra encode --python 3.12
  [ -f ~/.ssh/neve_tunnel ] || ssh-keygen -q -t ed25519 -N "" -C "neve-tunnel-$(hostname)" -f ~/.ssh/neve_tunnel
  cat ~/.ssh/neve_tunnel.pub
  ;;
start)
  label=$2; n=${3:-1}; p=${4:-}
  : "${NEVE_TUNNEL_HOST:?set NEVE_TUNNEL_HOST}"
  if pgrep -f "[n]eve.worker" >/dev/null; then echo "workers are running already: stop first" >&2; exit 1; fi
  if ! pgrep -f "while true; do [s]sh" >/dev/null && ! pgrep -f "[t]unnelmux.py" >/dev/null; then
    nohup bash -c "while true; do ssh -N -i ~/.ssh/neve_tunnel -o ExitOnForwardFailure=yes \
        -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -o StrictHostKeyChecking=accept-new \
        -L 8765:127.0.0.1:8765 $NEVE_TUNNEL_HOST; sleep 10; done" > ~/tunnel.log 2>&1 &
    sleep 5                     # (workers retry a claim that finds no tunnel yet)
  fi
  export NEVE_TOKEN=$(cat ~/neve/token)
  mkdir -p ~/work
  extra=()
  if [ -n "$p" ]; then extra+=(--workers "$p"); fi
  if [ "$n" -gt 1 ]; then
    # N instances share this machine: each plans for its share of memory and disk
    # (one instance alone would plan for all of it). They may share the token: each
    # worker process tells the dispatcher its own instance id.
    mem_kb=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo 2>/dev/null || true)
    disk_kb=$(df -Pk ~/work | awk 'NR == 2 {print $4}')
    if [ -n "$mem_kb" ]; then extra+=(--memory-budget "$((mem_kb / n))K"); fi
    if [ -n "$disk_kb" ]; then extra+=(--disk-budget "$((disk_kb / n))K"); fi
  fi
  cd src
  for i in $(seq 1 "$n"); do
    mkdir -p ~/work/$i
    nohup uv run -q --frozen --extra encode --python 3.12 python -m neve.worker http://127.0.0.1:8765 ~/work/$i \
        ${extra[@]+"${extra[@]}"} --label "$label" --wait > ~/worker-$i.log 2>&1 &
  done
  ;;
mux)
  # Replace the single tunnel with K tunnels (ports 18765..) behind a local relay on 8765,
  # for hosts far from the dispatcher. Running workers keep their URL; only uploads in
  # flight during the switch fail (their months go back in the queue).
  k=${2:-4}
  : "${NEVE_TUNNEL_HOST:?set NEVE_TUNNEL_HOST}"
  if pgrep -f "[t]unnelmux.py" >/dev/null; then echo "the relay is running already: stop first" >&2; exit 1; fi
  ports=""
  for j in $(seq 0 $((k - 1))); do
    p=$((18765 + j)); ports="$ports $p"
    nohup bash -c "while true; do ssh -N -i ~/.ssh/neve_tunnel -o ExitOnForwardFailure=yes \
        -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -o StrictHostKeyChecking=accept-new \
        -L $p:127.0.0.1:8765 $NEVE_TUNNEL_HOST; sleep 10; done" > ~/tunnel-$p.log 2>&1 &
  done
  sleep 8
  for pid in $(pgrep -f "L 8765:127[.]0[.]0[.]1:8765"); do kill "$pid"; done   # old loop + its ssh
  sleep 1
  nohup python3 ~/neve/cloud/tunnelmux.py --listen 8765 --backends $ports > ~/tunnelmux.log 2>&1 &
  ;;
idle-off)
  # idle = no unit folder in any work dir (a worker keeps one from claim until its send
  # is done, even while it only waits on downloads or uploads) and 15-min load < 1,
  # three checks in a row
  nohup bash -c 'idle=0; while sleep 600; do
      busy=0
      compgen -G "$HOME/work/*/[0-9][0-9][0-9][0-9]-[0-9][0-9]*" >/dev/null && busy=1
      l=$(cut -d" " -f3 /proc/loadavg)
      awk "BEGIN{exit !($l >= 1)}" && busy=1
      if [ $busy = 0 ]; then idle=$((idle+1)); else idle=0; fi
      if [ $idle -ge 3 ]; then echo "idle, powering off $(date -u)"; sudo shutdown -h now; fi
    done' > ~/idle.log 2>&1 &
  ;;
stop)
  # the tunnel loops first (else they restart ssh), then ssh, the relay and the workers;
  # the relay holds port 8765, so a later "start" could not open its tunnel
  pkill -f "while true; do [s]sh" || true; pkill -f "[n]eve_tunnel" || true
  pkill -f "[t]unnelmux.py" || true; pkill -f "[n]eve.worker" || true
  ;;
*) sed -n 2,20p "$0"; exit 2 ;;
esac
