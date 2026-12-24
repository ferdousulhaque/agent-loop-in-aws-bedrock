# Amazon Bedrock Agent Loop

A small Python example of a hand-written agent loop using Amazon Bedrock's Converse API. The agent answers AWS cost questions by looking up sample prices and calculating totals; a critic then checks the answer and can request a revision.

![Agent loop diagram](agent-loop-diagram.png)

## Requirements

- Python 3.10 or newer
- An AWS account with credentials available to the AWS SDK
- Amazon Bedrock access to the model configured below
- IAM permission to invoke the model (`bedrock:InvokeModel`)

The default model is Claude Haiku 4.5 through the `us-east-1` cross-region inference profile. Confirm that the model/profile is available to your account and region. Anthropic models may require submitting the one-time use-case form in the Bedrock console.

## Set up

From this directory, create and activate a virtual environment, then install the dependencies:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Configure AWS credentials using your preferred method, such as `aws configure`, an AWS IAM Identity Center (SSO) profile, or `aws login`. The script uses the standard boto3 credential chain.

## Run

Run the built-in example question:

```sh
python agent_loop.py
```

Or pass one question as a command-line argument:

```sh
python agent_loop.py "What do 3 t3.medium instances plus 500 GB of gp3 cost per month?"
```

The script reads `AWS_REGION` and `MODEL_ID` from the environment; defaults are `us-east-1` and `us.anthropic.claude-haiku-4-5-20251001-v1:0` respectively. Set these before running if you need a different region or inference profile:

```sh
export AWS_REGION=us-east-1
export MODEL_ID=us.anthropic.claude-haiku-4-5-20251001-v1:0
```

or Can try

```sh
export MODEL_ID=us.anthropic.claude-opus-4-5-20251101-v1:0
```

## Notes

- The example price table in `agent_loop.py` is illustrative, not live AWS pricing. Verify current prices on the AWS Pricing pages before making decisions.
- Running a question makes live Bedrock requests and can incur charges. The agent may call the model several times, and the critic can make additional calls.
- The model must be enabled for your account and the inference profile ID must match the selected region.
