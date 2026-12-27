"""Repeat code_03 unchanged with thinking enabled, using the original tests."""
import json
from pathlib import Path

import quality_check as q

post = q.post_chat


def thinking(base_url: str, body: dict) -> tuple[dict, float]:
    body["chat_template_kwargs"] = {"enable_thinking": True}
    return post(base_url, body)


q.post_chat = thinking
task = next(t for t in q.CORE_TASKS if t["id"] == "code_03")
ok, detail, elapsed, tokens, answer = q.run_task("http://127.0.0.1:18137/v1", "ling-3.3-flash", task)
result = {"pass": ok, "detail": detail, "elapsed_s": elapsed, "tokens": tokens, "answer": answer}
print(json.dumps(result, indent=2))
Path("code_retry.json").write_text(json.dumps(result, indent=2) + "\n")
