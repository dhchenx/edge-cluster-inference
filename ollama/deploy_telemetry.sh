#!/bin/bash
set -e

INVENTORY="myhosts.yaml"
PLAYBOOK="deploy_telemetry.yml"

echo "=== [Step 1] Testing SSH connectivity to all worker nodes ==="
ansible -i "$INVENTORY" nodes -m ping

echo ""
echo "=== [Step 2] Deploying pi_telemetry_agent.py to rp1~rp10 ==="
# 注：如果 worker 节点的 sudo 需要输入密码，请在命令末尾加上 -K 参数
ansible-playbook -i "$INVENTORY" "$PLAYBOOK"

echo ""
echo "=== [Step 3] Verifying HTTP /metrics from Controller (rp0) ==="
for i in $(seq 221 230); do
    URL="http://192.168.1.${i}:9101/metrics"
    RESP=$(curl -s --max-time 2 "$URL" || echo "FAILED")
    echo "192.168.1.${i}:9101 -> ${RESP}"
done

echo ""
echo "Deployment and verification finished!"