#!/bin/bash
# Rent one community pod from a GPU preference list (cheapest cost per question first) and check that CUDA works
# before anything else. A pod whose GPU fails the check is terminated at once. Prints "POD <id> <ip> <port> <gpu> <price>".
# Usage: rent.sh <name> "GPU id 1" "GPU id 2" ...
NAME=$1; shift
IMG=runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404
for g in "$@"; do
  out=$(runpodctl pod create --name "$NAME" --gpu-id "$g" --cloud-type COMMUNITY --image $IMG \
        --container-disk-in-gb 40 --volume-in-gb 20 --ports "22/tcp" --wait --wait-timeout 6m 2>&1)
  id=$(echo "$out" | python3 -c 'import json,sys
t=sys.stdin.read(); t=t[t.find("{"):]
try:
  d=json.loads(t); print(d.get("id",""))
except Exception: print("")' 2>/dev/null)
  if [ -z "$id" ]; then
    id=$(echo "$out" | grep -o 'pod [a-z0-9]\{14\}' | head -1 | cut -d' ' -f2)
    [ -n "$id" ] && { echo "wait failed for $g, removing $id" >&2; runpodctl pod remove "$id" >/dev/null 2>&1; }
    echo "unavailable: $g" >&2; continue
  fi
  for k in $(seq 1 24); do  # the ssh port can appear a little after the pod reports running
    info=$(runpodctl pod get "$id" 2>/dev/null)
    ip=$(echo "$info" | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["ssh"]["ip"])' 2>/dev/null)
    port=$(echo "$info" | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["ssh"]["port"])' 2>/dev/null)
    price=$(echo "$info" | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["costPerHr"])' 2>/dev/null)
    [ -n "$port" ] && [ -n "$ip" ] && break
    sleep 5
  done
  ok=$(ssh -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -i ~/.ssh/id_ed25519 -p "$port" root@"$ip" \
       'python3 -c "import torch; x=torch.ones(1024,1024,device=\"cuda\"); print(\"CUDA_OK\", torch.cuda.get_device_name(0), float((x@x).sum()))"; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader' 2>&1)
  echo "check on $g ($id): $(echo "$ok" | tail -3 | tr '\n' ' ')" >&2
  ok=$(echo "$ok" | grep CUDA_OK)
  if [ -z "$ok" ]; then
    echo "CUDA check failed on $g ($id); removing" >&2
    runpodctl pod remove "$id" >/dev/null 2>&1; continue
  fi
  echo "POD $id $ip $port $g $price"
  exit 0
done
exit 1
