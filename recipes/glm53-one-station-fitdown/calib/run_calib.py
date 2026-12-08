"""Route B calibration traffic: send prompts.jsonl one at a time (C1), 512 tokens, temperature 0.6.
Usage: python3 run_calib.py PORT prompts.jsonl"""
import json, sys, time, urllib.request
PORT, PATH = sys.argv[1], sys.argv[2]
tot = 0; t0 = time.time()
for line in open(PATH):
    r = json.loads(line)
    body = json.dumps({"model": "glm-5.3", "messages": [{"role": "user", "content": r["prompt"]}], "max_tokens": 512,
                       "temperature": 0.6, "seed": r["id"], "chat_template_kwargs": {"enable_thinking": r["thinking"]}}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", body, {"Content-Type": "application/json"})
    t = time.time(); o = json.load(urllib.request.urlopen(req, timeout=900)); dt = time.time() - t
    n = o["usage"]["completion_tokens"]; tot += n
    print(f"{r['id']:3d} {n} tok {dt:.1f} s {n/dt:.1f} tok/s", flush=True)
print(f"total {tot} tokens in {time.time()-t0:.0f} s")
