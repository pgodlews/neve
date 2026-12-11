#!/usr/bin/env bash
# Runs on the Azure spot VM (Ubuntu 24.04), started by systemd at every boot, so a
# spot eviction + restart resumes the validation where it stopped. When all months
# are done it deallocates its own VM (managed identity), so compute billing stops.
#
# Layout on the VM:
#   /data      persistent managed disk (code, venv, results)  <- survives eviction
#   /mnt       local temp NVMe (downloaded ERA5, wiped on deallocate)
set -euo pipefail
export PATH=$HOME/.local/bin:/root/.local/bin:$PATH
export UV_PROJECT_ENVIRONMENT=/data/venv UV_CACHE_DIR=/data/uv-cache
cd /data/neve
mkdir -p /mnt/neve /data/results
cloud/validate.sh /mnt/neve /data/results/validation-2024 2024 "$(nproc)" >> /data/results/validate.log 2>&1

# all done: deallocate this VM (stops compute charges; the disk is kept)
TOKEN=$(curl -s -H Metadata:true \
  "http://169.254.169.254/metadata/identity/oauth2/token?api-version=2018-02-01&resource=https://management.azure.com/" \
  | python3 -c "import sys,json;print(json.load(sys.stdin)['access_token'])")
ID=$(curl -s -H Metadata:true "http://169.254.169.254/metadata/instance/compute/resourceId?api-version=2021-02-01&format=text")
echo "deallocating $ID $(date -u)" >> /data/results/validate.log
curl -s -X POST -H "Authorization: Bearer $TOKEN" -H "Content-Length: 0" \
  "https://management.azure.com$ID/deallocate?api-version=2024-07-01"
