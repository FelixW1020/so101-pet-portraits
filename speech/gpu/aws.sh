#!/usr/bin/env bash
# One rented AWS machine for speech/: start it, copy to and from it, delete it.
#
#   gpu/aws.sh start      ask every us-west-2 zone for a g6e.xlarge (L40S 48 GB, $1.861 an hour)
#   gpu/aws.sh status     state, hours, dollars so far, what the GPU is doing
#   gpu/aws.sh push       code and prepared sets up;  gpu/aws.sh pull   results down
#   gpu/aws.sh run 'cmd'  run a command there;        gpu/aws.sh delete  delete machine and disk, after a pull
#
# Money: the machine turns itself off after MAX_MIN minutes whatever happens, and after 20 idle minutes
# (gpu/guard.sh). Off means the GPU is no longer paid for but the disk is kept (about 2 cents an hour), so a
# stop never loses results. `delete` ends the disk too.
set -euo pipefail
export AWS_REGION=us-west-2 AWS_PAGER=""
NAME=pet-speech TYPE=${TYPE:-g6e.xlarge} PRICE=${PRICE:-1.861} DISK=150 MAX_MIN=${MAX_MIN:-930}   # 15.5 h x $1.861 = $28.85
KEY_NAME=so101-hv KEY=~/.ssh/so101-hv-aws GROUP=so101-hv-ssh
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SSHO=(-i "$KEY" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10 -o ServerAliveInterval=20 -o UserKnownHostsFile=~/.ssh/known_hosts_pet)

find_it() { aws ec2 describe-instances --filters "Name=tag:Name,Values=$NAME" "Name=instance-state-name,Values=pending,running,stopping,stopped" \
  --query 'Reservations[].Instances[].[InstanceId,State.Name,PublicIpAddress,LaunchTime]' --output text; }
LAST="$HERE/../runs/speech/aws_host"   # copying results must still work after the AWS sign-in has run out
host() { h=$(find_it 2>/dev/null | awk '$2=="running"{print $3}' | head -1 || true); if [ -n "$h" ]; then echo "$h" > "$LAST"; else h=$(cat "$LAST" 2>/dev/null || true); fi; echo "$h"; }

case "${1:?start, status, push, pull, run or delete}" in
start)
  [ -z "$(find_it)" ] || { echo "There is one already:"; find_it; exit 1; }
  ami=$(aws ssm get-parameter --name /aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id --query Parameter.Value --output text)
  sg=$(aws ec2 describe-security-groups --filters "Name=group-name,Values=$GROUP" --query 'SecurityGroups[0].GroupId' --output text)
  # the clock starts at boot, before anything of ours has to work
  printf '#!/bin/bash\nshutdown -h +%s\n' "$MAX_MIN" > /tmp/pet-userdata.$$
  trap 'rm -f /tmp/pet-userdata.$$' EXIT
  for z in a b c d; do
    subnet=$(aws ec2 describe-subnets --filters "Name=availability-zone,Values=us-west-2$z" Name=default-for-az,Values=true --query 'Subnets[0].SubnetId' --output text)
    [ "$subnet" != None ] || continue
    if aws ec2 run-instances --image-id "$ami" --instance-type "$TYPE" --key-name "$KEY_NAME" --security-group-ids "$sg" --subnet-id "$subnet" \
        --associate-public-ip-address --instance-initiated-shutdown-behavior stop --user-data "file:///tmp/pet-userdata.$$" \
        --metadata-options HttpTokens=required \
        --block-device-mappings "DeviceName=/dev/sda1,Ebs={VolumeSize=$DISK,VolumeType=gp3,Throughput=250,DeleteOnTermination=true}" \
        --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$NAME}]" "ResourceType=volume,Tags=[{Key=Name,Value=$NAME}]" \
        --query 'Instances[0].InstanceId' --output text 2>/tmp/pet-err.$$; then
      echo "started in us-west-2$z"; rm -f /tmp/pet-err.$$; exit 0
    fi
    grep -o "InsufficientInstanceCapacity\|VcpuLimitExceeded\|Unsupported\|UnauthorizedOperation" /tmp/pet-err.$$ || cat /tmp/pet-err.$$
  done
  rm -f /tmp/pet-err.$$; echo "no zone had one free"; exit 2 ;;
status)
  find_it | while read -r id state ip since; do
    python3 -c "
import datetime as d, sys
h = (d.datetime.now(d.timezone.utc) - d.datetime.fromisoformat(sys.argv[1])).total_seconds() / 3600
print(f'$state, started {h:.2f} h ago, at most \${h * $PRICE:.2f} since then')" "$since"; done
  h=$(host); [ -z "$h" ] || ssh "${SSHO[@]}" ubuntu@"$h" 'nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv,noheader; uptime; df -h / | tail -1; tail -2 ~/guard.log 2>/dev/null' ;;
push)
  h=$(host); ssh "${SSHO[@]}" ubuntu@"$h" 'mkdir -p ~/pet/out'
  rsync -az -e "ssh ${SSHO[*]}" --exclude .venv --exclude __pycache__ --exclude runs --exclude '*.png' --exclude pressure.py "$HERE" "$HERE/../artist" "$HERE/../sim.py" ubuntu@"$h":pet/
  rsync -az -e "ssh ${SSHO[*]}" "$HERE/../runs/speech/doodles" ubuntu@"$h":pet/out/ ;;
pull)
  mkdir -p "$HERE/../runs/speech/aws"
  rsync -az -e "ssh ${SSHO[*]}" --exclude 'pictures*/*.png' ubuntu@"$(host)":pet/out/ "$HERE/../runs/speech/aws/" ;;
run) ssh "${SSHO[@]}" ubuntu@"$(host)" "${@:2}" ;;
delete)
  id=$(find_it | awk '{print $1}'); [ -n "$id" ] || { echo "nothing to delete"; exit 0; }
  aws ec2 terminate-instances --instance-ids $id --query 'TerminatingInstances[].CurrentState.Name' --output text ;;
esac
