"""Check extraction from a long prompt, then retry math_03 with thinking enabled."""
import json
import random
import secrets
from pathlib import Path

from bench import WORDS
from quality_check import CORE_TASKS, post_chat, run_task

base = "http://127.0.0.1:18137/v1"
model = "ling-3.3-flash"
rng = random.Random(1578)
parts = [rng.choice(WORDS) + str(rng.randrange(100)) for _ in range(9600)]
key = "FINCH-" + str(100000 + secrets.randbelow(900000))
parts.insert(4100, f"\nThe retrieval code is {key}.\n")
prompt = "Find the retrieval code in this log.\n" + " ".join(parts)
prompt += "\nWhat is the retrieval code? Reply with only the exact code."
response, elapsed = post_chat(base, {
    "model": model, "messages": [{"role": "user", "content": prompt}],
    "temperature": 0, "max_tokens": 32, "chat_template_kwargs": {"enable_thinking": False},
})
answer = response["choices"][0]["message"]["content"].strip()
result = {
    "prompt_tokens": response["usage"]["prompt_tokens"], "expected": key,
    "answer": answer, "pass": answer == key, "elapsed_s": elapsed,
}
task = next(t for t in CORE_TASKS if t["id"] == "math_03")
ok, detail, seconds, tokens, text = run_task(base, model, dict(task, kind="thinking_int"))
result["math_03_thinking"] = {
    "pass": ok, "answer": text, "detail": detail, "elapsed_s": seconds, "tokens": tokens,
}
print(json.dumps(result, indent=2))
Path("verify.json").write_text(json.dumps(result, indent=2) + "\n")
