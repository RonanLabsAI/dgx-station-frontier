"""Test exact retrieval near the 65,536 token cap."""
import json
import random
import sys
from pathlib import Path

from bench import WORDS
from quality_check import post_chat

rng = random.Random(1601)
parts = [rng.choice(WORDS) + str(rng.randrange(100)) for _ in range(17500)]
key = "SWIFT-" + sys.argv[1]
parts.insert(8318, f"\nThe retrieval code is {key}.\n")
prompt = "Find the retrieval code in this log.\n" + " ".join(parts)
prompt += "\nWhat is the retrieval code? Reply with only the exact code."
response, elapsed = post_chat("http://127.0.0.1:18137/v1", {
    "model": "ling-3.3-flash", "messages": [{"role": "user", "content": prompt}],
    "temperature": 0, "max_tokens": 32, "chat_template_kwargs": {"enable_thinking": False},
})
answer = response["choices"][0]["message"]["content"].strip()
result = {
    "prompt_tokens": response["usage"]["prompt_tokens"], "expected": key,
    "answer": answer, "pass": answer == key, "elapsed_s": elapsed,
}
print(json.dumps(result))
Path(f"long-{key}.json").write_text(json.dumps(result, indent=2) + "\n")
