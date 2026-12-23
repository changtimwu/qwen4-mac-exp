"""Send one image as a base64 data URL to an OpenAI-compatible server and print the answer.
Usage: python3 ask.py IMAGE.png "question" [http://127.0.0.1:8000]"""
import base64, json, sys, time, urllib.request
img, q = sys.argv[1], sys.argv[2]
URL = (sys.argv[3] if len(sys.argv) > 3 else "http://127.0.0.1:8000") + "/v1/chat/completions"
b64 = base64.b64encode(open(img, "rb").read()).decode()
body = {"model": "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS", "temperature": 0, "max_tokens": 300,
  "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
    {"type": "text", "text": q}]}]}
t = time.time()
r = urllib.request.urlopen(urllib.request.Request(URL,
    data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=600)
d = json.load(r); dt = time.time() - t
print(d["choices"][0]["message"]["content"]); print("---", f"{dt:.2f}s", d.get("usage"), d["choices"][0].get("finish_reason"))
