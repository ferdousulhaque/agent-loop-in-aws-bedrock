"""A hand-rolled agent loop on Amazon Bedrock (Converse API).

Run:  python agent_loop.py "What do 3 t3.medium instances plus 500 GB of gp3 cost per month?"
"""
import ast
import json
import operator
import os
import sys
import time

import boto3
from botocore.config import Config

REGION = os.environ.get("AWS_REGION", "us-east-1")
MODEL_ID = os.environ.get("MODEL_ID", "us.anthropic.claude-haiku-4-5-20251001-v1:0")

# Adaptive retries back off automatically on ThrottlingException (new accounts have low quotas).
bedrock = boto3.client("bedrock-runtime", region_name=REGION,
                       config=Config(retries={"max_attempts": 6, "mode": "adaptive"}))

SYSTEM = (
    "You are an AWS cost assistant. Use the tools to look up prices and do arithmetic. "
    "Never guess a price: if lookup_price has no data, say so. "
    "Show the final monthly total in USD and the line items behind it."
)

# ---------------------------------------------------------------- tools

# Sample on-demand prices (USD). Illustration only: check the AWS Pricing page.
PRICES = {
    ("ec2", "t3.micro", "us-east-1"): {"unit": "hour", "usd": 0.0104},
    ("ec2", "t3.medium", "us-east-1"): {"unit": "hour", "usd": 0.0416},
    ("ec2", "m7g.large", "us-east-1"): {"unit": "hour", "usd": 0.0816},
    ("ebs", "gp3", "us-east-1"): {"unit": "GB-month", "usd": 0.08},
    ("s3", "standard", "us-east-1"): {"unit": "GB-month", "usd": 0.023},
}


def lookup_price(service: str, sku: str, region: str = "us-east-1") -> dict:
    key = (service.lower(), sku.lower(), region.lower())
    if key not in PRICES:
        raise KeyError(f"No price for {service}/{sku} in {region}")
    return {"service": service, "sku": sku, "region": region, **PRICES[key]}


_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg,
}


def calculate(expression: str) -> dict:
    """Safe arithmetic: numbers and + - * / ** only. No eval()."""
    if len(expression) > 200:
        raise ValueError("Expression too long")

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 10:
                raise ValueError("Exponent too large")  # 9**9**9 would hang the process
            return _OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ValueError(f"Unsupported expression: {expression}")
    return {"expression": expression, "result": round(ev(ast.parse(expression, mode="eval")), 4)}


TOOLS = {"lookup_price": lookup_price, "calculate": calculate}

TOOL_CONFIG = {
    "tools": [
        {"toolSpec": {
            "name": "lookup_price",
            "description": "Get the on-demand price of one AWS SKU. Returns unit and USD price per unit.",
            "inputSchema": {"json": {
                "type": "object",
                "properties": {
                    "service": {"type": "string", "description": "ec2, ebs or s3"},
                    "sku": {"type": "string", "description": "e.g. t3.medium, gp3, standard"},
                    "region": {"type": "string", "description": "AWS region code, default us-east-1"},
                },
                "required": ["service", "sku"],
            }},
        }},
        {"toolSpec": {
            "name": "calculate",
            "description": "Evaluate an arithmetic expression, e.g. '3 * 0.0416 * 730'. Use for every calculation.",
            "inputSchema": {"json": {
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"],
            }},
        }},
    ]
}

# ---------------------------------------------------------------- the loop


def run_tool(tool_use: dict) -> dict:
    """Execute one tool call and wrap the outcome as a toolResult block."""
    name, args = tool_use["name"], tool_use["input"]
    try:
        if name not in TOOLS:
            raise ValueError(f"Unknown tool: {name}")
        output = TOOLS[name](**args)
        return {"toolResult": {"toolUseId": tool_use["toolUseId"],
                               "content": [{"json": output}], "status": "success"}}
    except Exception as exc:  # the model sees the error and can recover
        return {"toolResult": {"toolUseId": tool_use["toolUseId"],
                               "content": [{"text": f"{type(exc).__name__}: {exc}"}], "status": "error"}}


def text_of(message: dict) -> str:
    return "".join(block.get("text", "") for block in message["content"])


def run_agent(messages: list, max_turns: int = 8, token_budget: int = 30_000) -> dict:
    """Reason -> act -> observe until the model stops asking for tools."""
    tokens_used = 0
    trace = []
    for turn in range(1, max_turns + 1):
        started = time.perf_counter()
        resp = bedrock.converse(
            modelId=MODEL_ID,
            system=[{"text": SYSTEM}],
            messages=messages,
            toolConfig=TOOL_CONFIG,
            inferenceConfig={"maxTokens": 1024, "temperature": 0},
        )
        message, stop = resp["output"]["message"], resp["stopReason"]
        tokens_used += resp["usage"]["totalTokens"]
        messages.append(message)  # the assistant turn goes into history as-is

        calls = [b["toolUse"] for b in message["content"] if "toolUse" in b]
        trace.append({"turn": turn, "stop": stop, "tools": [c["name"] for c in calls],
                      "tokens": resp["usage"]["totalTokens"],
                      "ms": round((time.perf_counter() - started) * 1000)})
        print(f"turn {turn}: stop={stop} tools={[c['name'] for c in calls]} "
              f"tokens={resp['usage']['totalTokens']} (total {tokens_used})")

        if stop == "end_turn":
            return {"answer": text_of(message), "stop": stop, "turns": turn, "tokens": tokens_used, "trace": trace}

        if stop == "tool_use":
            results = [run_tool(call) for call in calls]  # answer EVERY toolUse
            messages.append({"role": "user", "content": results})
            if tokens_used > token_budget:
                return {"answer": "Stopped: token budget exceeded.", "stop": "budget", "turns": turn,
                        "tokens": tokens_used, "trace": trace}
            continue

        # max_tokens, guardrail_intervened, content_filtered, ...
        return {"answer": f"Stopped early: {stop}. Partial: {text_of(message)}",
                "stop": stop, "turns": turn, "tokens": tokens_used, "trace": trace}

    return {"answer": f"Stopped: no answer after {max_turns} turns.", "stop": "max_turns", "turns": max_turns,
            "tokens": tokens_used, "trace": trace}

# ---------------------------------------------------------------- evaluation loop

CRITIC_SYSTEM = (
    "You review answers from an AWS cost assistant. You get the question, the tool calls "
    "and results, and the final answer. Check: every price came from a tool result, every "
    "number matches the calculate results, and the question is fully answered. "
    'Reply with JSON only: {"verdict": "pass" or "fail", "issues": ["..."]}'
)


def tool_log(messages: list) -> str:
    lines = []
    for m in messages:
        for b in m["content"]:
            if "toolUse" in b:
                lines.append(f"CALL {b['toolUse']['name']} {json.dumps(b['toolUse']['input'])}")
            if "toolResult" in b:
                lines.append(f"RESULT {json.dumps(b['toolResult']['content'])}")
    return "\n".join(lines) or "(no tool calls)"


def critique(question: str, messages: list, answer: str) -> dict:
    prompt = f"QUESTION:\n{question}\n\nTOOL LOG:\n{tool_log(messages)}\n\nANSWER:\n{answer}"
    resp = bedrock.converse(
        modelId=MODEL_ID,
        system=[{"text": CRITIC_SYSTEM}],
        messages=[{"role": "user", "content": [{"text": prompt}]}],
        inferenceConfig={"maxTokens": 512, "temperature": 0},
    )
    raw = text_of(resp["output"]["message"])
    try:
        return json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
    except ValueError:
        return {"verdict": "fail", "issues": [f"Critic returned non-JSON: {raw[:200]}"]}


def ask(question: str, max_revisions: int = 1) -> dict:
    messages = [{"role": "user", "content": [{"text": question}]}]
    result = run_agent(messages)
    for revision in range(max_revisions + 1):
        # Only review a finished answer. After a budget/turn stop the history ends on a
        # user toolResult turn; appending another user turn would make Converse reject it.
        if result["stop"] != "end_turn":
            break
        review = critique(question, messages, result["answer"])
        result["review"] = review
        print("critic:", review)
        if review.get("verdict") == "pass" or revision == max_revisions:
            break
        messages.append({"role": "user", "content": [{"text":
            "A reviewer found problems with your answer:\n- " + "\n- ".join(review.get("issues", []))
            + "\nFix them, using the tools again if needed."}]})
        result = run_agent(messages)
    return result


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or (
        "What would 3 t3.medium instances running 24/7 plus 500 GB of gp3 storage "
        "cost per month in us-east-1? Use 730 hours per month."
    )
    out = ask(q)
    print("\n" + out["answer"])
