import os, json, subprocess, time, glob, requests

def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr)

def tg(msg):
    t, c = os.environ.get("TG_TOKEN"), os.environ.get("TG_CHAT_ID")
    if t and c:
        requests.post(f"https://api.telegram.org/bot{t}/sendMessage",
                      data={"chat_id": c, "text": msg[:3500]}, timeout=20)

kid = json.load(open("kaggle/kernel-metadata.json"))["id"]

rc, out = sh("kaggle kernels push -p kaggle")
if rc != 0:
    print("KAGGLE PUSH FAILED:\n" + out); tg("Kaggle push failed:\n" + out[-800:]); raise SystemExit(1)

status = ""
for _ in range(40):                      # 40 x 30s = 20 min max
    time.sleep(30)
    _, status = sh(f"kaggle kernels status {kid}")
    s = status.lower()
    if "complete" in s or "error" in s or "cancel" in s:
        break
else:
    tg("Kaggle run timed out (20 min)."); raise SystemExit(1)

sh(f"kaggle kernels output {kid} -p out")
log = ""
for f in glob.glob("out/**/*", recursive=True):
    if os.path.isfile(f) and f.endswith((".log", ".txt")):
        log += open(f, errors="ignore").read()
tail = "\n".join(log.splitlines()[-200:])

passed = "RESULT: PASS" in log
verdict = "PASS" if passed else "FAIL"
with open("progress.md", "a", encoding="utf-8") as fh:
    fh.write(f"\n- {time.strftime('%Y-%m-%d %H:%M')} UTC run: {verdict}\n")

sh('git config user.name "agent-bot"')
sh('git config user.email "agent-bot@users.noreply.github.com"')
sh("git add progress.md")
sh(f'git commit -m "agent run: {verdict}"')
sh("git push")

tg(f"Run {verdict}\n\n{tail[-1500:]}")
raise SystemExit(0 if passed else 1)
