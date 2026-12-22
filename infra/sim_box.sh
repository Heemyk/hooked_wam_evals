#!/usr/bin/env bash
# Manage the AWS Isaac Sim box from your laptop.
#
#   infra/sim_box.sh launch      # create SG + key (if missing), launch instance, idle-stop alarm
#   infra/sim_box.sh provision   # rsync repo + run infra/provision_sim_box.sh on the box
#   infra/sim_box.sh start|stop|status|ssh|ip
#   infra/sim_box.sh terminate   # delete the instance (and its disk)
#
# State lives in infra/.sim_box (instance id); gitignored. Override defaults via env vars.
set -euo pipefail

REGION=${REGION:-us-east-1}
# g6.2xlarge (L4) is cheaper per perf but often out of capacity in us-east-1; g5.2xlarge (A10G) works.
INSTANCE_TYPE=${INSTANCE_TYPE:-g5.2xlarge}
# Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04) 20250902: driver 570.172.
# Newer DLAMIs (driver 620 / CUDA 13.5) crash Isaac Sim 5.0's RTX renderer. Do not "upgrade".
AMI=${AMI:-ami-0030960bb8cb54617}
DISK_GB=${DISK_GB:-150}
KEY_NAME=${KEY_NAME:-simevals-dz}
KEY_FILE=${KEY_FILE:-$HOME/.ssh/$KEY_NAME.pem}
SG_NAME=${SG_NAME:-simevals-dz-ssh}
NAME_TAG=${NAME_TAG:-simevals-sim}
IDLE_MINUTES=${IDLE_MINUTES:-60}   # stop after this long below 3% CPU

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(dirname "$HERE")
STATE="$HERE/.sim_box"
aws_() { aws --region "$REGION" "$@"; }
die() { echo "error: $*" >&2; exit 1; }

instance_id() {
  [[ -s $STATE ]] || die "no instance recorded in $STATE (run: $0 launch)"
  cat "$STATE"
}
public_ip() {
  aws_ ec2 describe-instances --instance-ids "$(instance_id)" \
    --query 'Reservations[0].Instances[0].PublicIpAddress' --output text
}
ssh_() { ssh -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new "ubuntu@$(public_ip)" "$@"; }

ensure_key() {
  if ! aws_ ec2 describe-key-pairs --key-names "$KEY_NAME" >/dev/null 2>&1; then
    [[ -e $KEY_FILE ]] && die "$KEY_FILE exists but key pair $KEY_NAME is not in AWS"
    aws_ ec2 create-key-pair --key-name "$KEY_NAME" --query KeyMaterial --output text > "$KEY_FILE"
    chmod 600 "$KEY_FILE"
  fi
  [[ -e $KEY_FILE ]] || die "key pair $KEY_NAME exists in AWS but $KEY_FILE is missing"
}

ensure_sg() {  # SSH from your current public IP only
  local sg my_ip
  sg=$(aws_ ec2 describe-security-groups --filters "Name=group-name,Values=$SG_NAME" \
        --query 'SecurityGroups[0].GroupId' --output text)
  if [[ $sg == None ]]; then
    sg=$(aws_ ec2 create-security-group --group-name "$SG_NAME" \
          --description "sim-evals sim box: SSH from owner IP" --query GroupId --output text)
  fi
  my_ip=$(curl -fsS https://checkip.amazonaws.com)
  aws_ ec2 authorize-security-group-ingress --group-id "$sg" --protocol tcp --port 22 \
    --cidr "$my_ip/32" >/dev/null 2>&1 || true   # already present
  echo "$sg"
}

cmd_launch() {
  [[ -s $STATE ]] && die "instance $(cat "$STATE") already recorded; terminate it first"
  ensure_key
  local sg id
  sg=$(ensure_sg)
  id=$(aws_ ec2 run-instances --image-id "$AMI" --instance-type "$INSTANCE_TYPE" \
        --key-name "$KEY_NAME" --security-group-ids "$sg" \
        --block-device-mappings "DeviceName=/dev/sda1,Ebs={VolumeSize=$DISK_GB,VolumeType=gp3,DeleteOnTermination=true}" \
        --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$NAME_TAG}]" \
        --query 'Instances[0].InstanceId' --output text)
  echo "$id" > "$STATE"
  echo "launched $id; waiting for running..."
  aws_ ec2 wait instance-running --instance-ids "$id"
  idle_alarm "$id"
  echo "running at $(public_ip); idle-stop alarm after ${IDLE_MINUTES} min. Next: $0 provision"
}

cmd_provision() {
  aws_ ec2 wait instance-status-ok --instance-ids "$(instance_id)"
  rsync -az --delete -e "ssh -i $KEY_FILE -o StrictHostKeyChecking=accept-new" \
    --exclude .venv --exclude assets --exclude smoke_out --exclude 'smoke_out.log' --exclude runs --exclude dz_logs --exclude checkpoints --exclude '__pycache__' \
    --exclude thesis.txt --exclude 'infra/.sim_box' --exclude .git \
    "$REPO/" "ubuntu@$(public_ip):~/sim-evals/"
  ssh_ 'bash ~/sim-evals/infra/provision_sim_box.sh'
}

cmd_sync() {  # push code changes only (fast; no reprovision)
  rsync -az -e "ssh -i $KEY_FILE -o StrictHostKeyChecking=accept-new" --exclude .venv --exclude assets --exclude runs --exclude '__pycache__' \
    --exclude thesis.txt --exclude .git --exclude 'infra/.sim_box' "$REPO/" "ubuntu@$(public_ip):~/sim-evals/"
}

cmd_pull() {  # fetch runs/ back to the laptop
  rsync -az -e "ssh -i $KEY_FILE -o StrictHostKeyChecking=accept-new" "ubuntu@$(public_ip):~/sim-evals/runs/" "$REPO/runs/"
}

# Idle-stop alarm. Missing data (instance stopped) counts as not idle: otherwise CloudWatch looks
# back past the stopped gap to idle minutes from the previous session and stops the instance
# minutes after `start`. Re-applied (and reset to OK) on every start.
idle_alarm() {
  aws_ cloudwatch put-metric-alarm --alarm-name "$NAME_TAG-idle-stop" \
    --namespace AWS/EC2 --metric-name CPUUtilization --dimensions "Name=InstanceId,Value=$1" \
    --statistic Average --period 300 --evaluation-periods $((IDLE_MINUTES / 5)) \
    --threshold 3 --comparison-operator LessThanThreshold --treat-missing-data notBreaching \
    --alarm-actions "arn:aws:automate:$REGION:ec2:stop"
  aws_ cloudwatch set-alarm-state --alarm-name "$NAME_TAG-idle-stop" --state-value OK \
    --state-reason "instance (re)started"
}

case ${1:-} in
  launch) cmd_launch ;;
  provision) cmd_provision ;;
  sync) cmd_sync ;;
  pull) cmd_pull ;;
  start) aws_ ec2 start-instances --instance-ids "$(instance_id)" >/dev/null
         aws_ ec2 wait instance-running --instance-ids "$(instance_id)"; idle_alarm "$(instance_id)"
         echo "running at $(public_ip)" ;;
  stop) aws_ ec2 stop-instances --instance-ids "$(instance_id)" --query 'StoppingInstances[0].CurrentState.Name' --output text ;;
  status) aws_ ec2 describe-instances --instance-ids "$(instance_id)" \
            --query 'Reservations[0].Instances[0].[InstanceId,InstanceType,State.Name,PublicIpAddress]' --output text ;;
  ip) public_ip ;;
  ssh) shift; ssh_ "$@" ;;
  terminate)
    aws_ ec2 terminate-instances --instance-ids "$(instance_id)" >/dev/null
    aws_ cloudwatch delete-alarms --alarm-names "$NAME_TAG-idle-stop"
    rm -f "$STATE"; echo "terminated" ;;
  *) sed -n '2,10p' "$0"; exit 1 ;;
esac
