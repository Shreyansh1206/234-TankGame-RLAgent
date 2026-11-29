#!/bin/bash
# Overnight health check for the AWS run t2: fixes SSH ingress if the campus IP rotated, prints learner/actor state,
# and pulls the latest checkpoint + log to runs/t2_aws/ locally.
cd /home/shrey/Documents/234-agent
SG=${SG:?set SG}; LP=${LEARNER_IP:?set LEARNER_IP}; AP=${ACTOR_IP:-}
O="-i $HOME/.ssh/claude-234 -o BatchMode=yes -o ConnectTimeout=10 -n"
IP=$(curl -s --max-time 10 https://checkip.amazonaws.com)
if [ -n "$IP" ] && ! aws --profile claude-ec2 --region us-east-1 ec2 describe-security-groups --group-ids $SG \
     --query 'SecurityGroups[0].IpPermissions[].IpRanges[].CidrIp' --output text | grep -q "$IP/32"; then
  aws --profile claude-ec2 --region us-east-1 ec2 authorize-security-group-ingress --group-id $SG --protocol tcp --port 22 \
     --cidr $IP/32 >/dev/null && echo "ingress added for $IP"
fi
aws --profile claude-ec2 --region us-east-1 ec2 describe-instances --instance-ids i-0b8f6e406e7480dd2 i-0491eb8b04b3b5343 \
  --query 'Reservations[].Instances[].[InstanceType,State.Name]' --output text | tr '\n' ' '; echo
echo "learner: $(timeout 20 ssh $O ubuntu@$LP 'pgrep -fc "[r]ole learner"') procs; actor: $(timeout 20 ssh $O ubuntu@$AP 'pgrep -fc "[r]ole actor"') procs"
timeout 20 ssh $O ubuntu@$LP 'grep "^upd\|Error\|Traceback\|phase ->\|PHASE" ~/234/runs/t2.out | tail -3; ls ~/234/runs/t2/*.pt | tail -2; date -u'
mkdir -p runs/t2_aws
timeout 200 rsync -az -e "ssh ${O% -n}" ubuntu@$LP:~/234/runs/t2/ckpt_latest.pt ubuntu@$LP:~/234/runs/t2/log.csv runs/t2_aws/ && echo "pulled ckpt_latest"
