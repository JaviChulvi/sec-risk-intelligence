#!/usr/bin/env bash
# Create or update the hosted calibration app. Run from AWS CloudShell or any
# shell with AWS credentials:  bash cloud/deploy.sh
set -euo pipefail
cd "$(dirname "$0")/.."
STACK="${STACK:-tfm-calibration}"
export AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION:-${AWS_REGION:-eu-north-1}}"

aws cloudformation deploy --stack-name "$STACK" --template-file cloud/template.yaml \
  --capabilities CAPABILITY_IAM --no-fail-on-empty-changeset
output() { aws cloudformation describe-stacks --stack-name "$STACK" \
  --query "Stacks[0].Outputs[?OutputKey=='$1'].OutputValue" --output text; }
BUCKET="$(output Bucket)"; FUNCTION="$(output Function)"; URL="$(output Url)"

python3 -m pip install -q requests boto3 >/dev/null
python3 cloud/build_package.py cloud/build/calibration.zip
aws lambda update-function-code --function-name "$FUNCTION" \
  --zip-file fileb://cloud/build/calibration.zip --query LastModified --output text
aws lambda wait function-updated --function-name "$FUNCTION"

python3 cloud/admin.py --bucket "$BUCKET" seed
python3 cloud/admin.py --bucket "$BUCKET" users-init

echo
echo "Web:    $URL"
echo "Bucket: $BUCKET"
