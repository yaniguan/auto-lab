#!/usr/bin/env python3
"""Supervise one Lambda H100: provision package, run, back up, and terminate."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shlex
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
import base64
from pathlib import Path

BASE = Path(os.environ.get("TOOLCALL_SUPERVISOR_DIR", "./work/supervisor"))
RUN = BASE / "run"
RESULTS = BASE / "results"
KEY = Path(os.environ.get("LAMBDA_SSH_KEY_PATH", "~/.ssh/id_ed25519")).expanduser()
API = "https://cloud.lambda.ai/api/v1"
CAP = 58.0
STOP_WORK = 55.5
FORCE = 57.6
PRICE = 4.89
REMOTE = os.environ.get("TOOLCALL_REMOTE_DIR", "$HOME/showcase/code")
MAX_PROVISIONS = 3  # two failed attempts plus the authorized us-southeast-1 instance; no further launch

def log(msg):
    line = "[%s] %s" % (time.strftime("%Y-%m-%d %H:%M:%S %Z"), msg)
    print(line, flush=True)
    with (RUN / "supervisor.log").open("a") as f:
        f.write(line + "\n")

def atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.%d" % threading.get_ident())
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    os.replace(tmp, path)

def load():
    return json.loads((RUN / "instance.json").read_text())

def save(st):
    atomic(RUN / "instance.json", st)

def api(method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(API + path, data=data, method=method)
    key = os.environ["LAMBDA_API_KEY"]
    req.add_header("Authorization", "Basic " + base64.b64encode((key + ":").encode()).decode())
    req.add_header("Content-Type", "application/json")
    req.add_header("Accept", "application/json")
    req.add_header("User-Agent", "curl/8.5.0")
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())

def ssh_opts():
    return ["-i", str(KEY), "-o", "StrictHostKeyChecking=accept-new",
            "-o", "UserKnownHostsFile=" + str(RUN / "known_hosts"),
            "-o", "LogLevel=ERROR", "-o", "ConnectTimeout=20", "-o", "BatchMode=yes",
            "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3"]

def ssh(st, cmd, timeout=120):
    return subprocess.run(["ssh", *ssh_opts(), "ubuntu@" + st["ip"], cmd],
                          capture_output=True, text=True, timeout=timeout)

def spend(st):
    end = st.get("terminated_at") or time.time()
    return float(st.get("prior_spend_usd", 0)) + (end - float(st["launched_at"])) / 3600 * float(st["price_per_hour"])

def active_instances():
    return [x for x in api("GET", "/instances")["data"]
            if x.get("status") not in ("terminated",)]

def launch(prior=0.0, history=None, avoid=None):
    history = list(history or [])
    avoid = list(avoid or [])
    existing = active_instances()
    if existing:
        raise RuntimeError("refusing to launch; existing instances: " + str([(x["id"], x["status"]) for x in existing]))
    types = api("GET", "/instance-types")["data"]
    info = types["gpu_1x_h100_sxm5"]
    price = info["instance_type"]["price_cents_per_hour"] / 100.0
    if price > PRICE + 0.001:
        raise RuntimeError("H100 price increased to " + str(price))
    regions = [r["name"] for r in info["regions_with_capacity_available"] if r["name"] == "us-southeast-1"]
    regions = [r for r in regions if r not in avoid] + [r for r in regions if r in avoid]
    last = None
    for region in regions:
        started = time.time()
        try:
            res = api("POST", "/instance-operations/launch", {
                "region_name": region, "instance_type_name": "gpu_1x_h100_sxm5",
                "ssh_key_names": [os.environ.get("LAMBDA_SSH_KEY_NAME", "default-ssh-key")], "name": "showcase-toolcall"})
        except urllib.error.HTTPError as e:
            last = "HTTP %s %s" % (e.code, e.read().decode(errors="replace")[:300])
            log("launch failed in %s: %s" % (region, last))
            continue
        ids = res.get("data", {}).get("instance_ids", [])
        if not ids:
            raise RuntimeError("launch returned no instance id")
        st = {"instance_id": ids[0], "name": "showcase-toolcall", "instance_type": "gpu_1x_h100_sxm5",
              "region": region, "price_per_hour": price, "ip": None, "status": "launching",
              "launched_at": started, "launched_at_local": time.strftime("%Y-%m-%d %H:%M:%S %Z", time.localtime(started)),
              "prior_spend_usd": prior, "history": history, "tried_regions": avoid + [region],
              "hard_cap_usd": CAP, "stop_work_usd": STOP_WORK, "base_model": "Qwen/Qwen3-8B",
              "remote_dir": REMOTE, "results_dir": str(RESULTS / ids[0]), "job_started": False,
              "spend_usd": round(prior, 3)}
        save(st)
        with open(BASE / "instances.txt", "a") as f:
            f.write("%s LAUNCH %s gpu_1x_h100_sxm5 $%.2f/h region=%s name=showcase-toolcall hard_cap_usd=58\n" %
                    (st["launched_at_local"], ids[0], price, region))
        log("launched %s region=%s" % (ids[0], region))
        return st
    raise RuntimeError("no H100 SXM launched: " + str(last))

def terminate_wait(st):
    while True:
        try:
            xs = active_instances()
            match = [x for x in xs if x["id"] == st["instance_id"]]
            if not match:
                break
            if match[0].get("status") != "terminating":
                api("POST", "/instance-operations/terminate", {"instance_ids": [st["instance_id"]]})
                log("terminate requested for " + st["instance_id"])
        except urllib.error.HTTPError as e:
            log("termination check HTTP %d" % e.code)
        except Exception as e:
            log("termination check failed: " + repr(e))
        time.sleep(10)
    st["terminated_at"] = time.time()
    st["status"] = "terminated"
    st["spend_usd"] = round(spend(st), 3)
    save(st)
    with open(BASE / "instances.txt", "a") as f:
        f.write("%s %s spend_usd=%.2f terminated\n" % (time.strftime("%Y-%m-%d %H:%M:%S %Z"), st["instance_id"], st["spend_usd"]))
    log("confirmed terminated %s spend=%.2f" % (st["instance_id"], st["spend_usd"]))

REMOTE_SUMS = r"""
cd "${TOOLCALL_REMOTE_DIR:-$HOME/showcase/code}" && python3 - << 'PY'
import hashlib, json, os
out = {}
for root in ("runs/showcase", "results/showcase"):
 for dp, dirs, files in os.walk(root):
  dirs[:] = [d for d in dirs if d != "hf"]
  if "/checkpoints/" in dp and os.path.basename(dp).startswith("step_") and not os.path.exists(os.path.join(dp, "COMPLETE")):
   continue
  for name in files:
   p = os.path.join(dp, name)
   if name.startswith("gpu_samples") or name in ("metrics_live.json",) or name.endswith(".tmp"):
    continue
   if os.path.islink(p) or not os.path.isfile(p):
    continue
   # Hash checkpoints and all evaluation/profile artifacts; sampler files stop with the job.
   h = hashlib.sha256()
   with open(p, "rb") as f:
    for b in iter(lambda: f.read(1 << 20), b""):
     h.update(b)
   out[p] = h.hexdigest()
print(json.dumps(out))
PY
"""

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def verify(st):
    dest = RESULTS / st["instance_id"]
    r = ssh(st, REMOTE_SUMS, timeout=600)
    if r.returncode:
        return False, "remote checksum rc=%s %s" % (r.returncode, r.stderr[-300:])
    remote = json.loads(r.stdout)
    bad = []
    for p, h in remote.items():
        parts = Path(p).parts
        if "profile_sft" in "/".join(parts) or "profile_grpo" in "/".join(parts):
            pass
        if Path(p).name in ("trainer.pt", "model.safetensors") or Path(p).name.startswith(("optimizer", "rng_state")):
            continue
        f = dest / p
        if not f.is_file():
            bad.append(p + " missing")
        elif sha(f) != h:
            bad.append(p + " checksum mismatch")
    atomic(dest / "backup_sha256.json", {"checked": len(remote), "bad": bad, "time": time.time(), "files": remote})
    return not bad, "%d files checked; %d differences %s" % (len(remote), len(bad), bad[:5])

def pull(st, tag, check=False):
    if not st.get("ip") or not st.get("uploaded"):
        return True
    dest = RESULTS / st["instance_id"]
    dest.mkdir(parents=True, exist_ok=True)
    try:
        from incremental_transfer import sync_results
        ok, note = sync_results(st, tag, dest=dest, base=BASE, run=RUN, export_root=BASE / "exports",
                                large_export_bytes=1024**3, ssh_options=ssh_opts(), logger=log)
        if ok and check:
            ok, v = verify(st)
            note += "; " + v
    except Exception as e:
        ok, note = False, "backup failed: " + repr(e)
    log(note)
    st["last_pull_ok"] = bool(ok)
    st["last_pull"] = time.time()
    if check:
        st["backup_verified"] = bool(ok)
    save(st)
    return bool(ok)

def remote_metrics(st):
    cmd = r"""cd "${TOOLCALL_REMOTE_DIR:-$HOME/showcase/code}" 2>/dev/null || exit 0
python3 - << 'PY'
import json, os, subprocess
from pathlib import Path
res = Path("results/showcase/toolcall")
d = {"current_stage": (res/"stages/CURRENT").read_text().strip() if (res/"stages/CURRENT").exists() else None,
     "markers": sorted(p.name for p in (res/"stages").glob("*")) if (res/"stages").exists() else []}
d["job_running"] = subprocess.run(["pgrep","-f","[r]un_toolcall.sh"],capture_output=True).returncode == 0
try:
 d["metrics"] = json.loads((res/"metrics_live.json").read_text())
except Exception:
 d["metrics"] = None
try:
 d["projection"] = json.loads(subprocess.check_output(["python3","scripts/showcase/toolcall_budget.py"],text=True,timeout=20))
except Exception:
 d["projection"] = None
try:
 d["projection"] = json.loads((res/"budget_projection.json").read_text())
except Exception:
 pass
if "JOB_STOPPED" in d["markers"]:
 try:
  cur = d["current_stage"] or ""
  d["stopped"] = json.loads((res/"stages/JOB_STOPPED").read_text())
  p = res/"logs"/(cur+".log")
  d["error_tail"] = p.read_text(errors="replace")[-3000:] if p.exists() else ""
 except Exception:
  pass
steps=[]
for p in Path("runs/showcase/toolcall").glob("*/steps.jsonl"):
 if not p.parent.name.startswith("profile"):
  steps.append(p)
d["runs"]={}
for p in sorted(steps):
 rows=[]
 for line in p.read_text(errors="replace").splitlines()[-200:]:
  try:
   x=json.loads(line)
   if x.get("type")!="run_meta":
    rows.append({k:x.get(k) for k in ("step","loss","reward_mean","strict_rate","kl_to_sft","tokens_per_s","gpu_mem_peak_gb","step_time_s","train_s") if k in x})
  except Exception:
   pass
 d["runs"][p.parent.name]=rows
d["evals"]={}
for p in (res/"eval").glob("*/summary.json"):
 try: d["evals"][p.parent.name]=json.loads(p.read_text()).get("results")
 except Exception: pass
print(json.dumps(d))
PY"""
    r = ssh(st, cmd, timeout=90)
    if r.returncode:
        raise RuntimeError("status ssh rc=%d %s" % (r.returncode, r.stderr[-200:]))
    return json.loads(r.stdout) if r.stdout.strip() else {}

def collect(st):
    d = remote_metrics(st)
    st["current_stage"] = d.get("current_stage")
    st["markers"] = d.get("markers", [])
    st["spend_usd"] = round(spend(st), 3)
    save(st)
    projection = d.get("projection")
    if projection:
        both = projection.get("with_second_seed", {}).get("projected_total_usd")
        d["budget_warning"] = bool(both is not None and both > 56.0 and "tool_grpo_s1.skipped" not in d.get("markers", []))
    out = {"instance_id": st["instance_id"], "ip": st.get("ip"), "status": st["status"],
           "updated_at": time.time(), "updated_at_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
           "spend_usd": st["spend_usd"], "hard_cap_usd": CAP,
           "last_pull_ok": st.get("last_pull_ok"), **d}
    atomic(RUN / "metrics_live.json", out)
    return d

def stop_remote(st):
    cmd = r"""if [ -f ${TOOLCALL_JOB_HOME:-$HOME/showcase}/job.pid ]; then
 pid=$(cat ${TOOLCALL_JOB_HOME:-$HOME/showcase}/job.pid)
 pgid=$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ')
 if [ -n "$pgid" ] && [ "$pgid" -gt 1 ]; then
  kill -TERM -- -"$pgid" 2>/dev/null || true
  sleep 5
  kill -KILL -- -"$pgid" 2>/dev/null || true
 fi
fi
sync"""
    try:
        ssh(st, cmd, timeout=60)
    except Exception as e:
        log("stop remote failed: " + repr(e))

def finish(st, reason):
    log("finishing: " + reason)
    st["status"] = "finishing"
    st["finish_reason"] = reason
    save(st)
    if st.get("ip") and st.get("uploaded"):
        try:
            collect(st)
        except Exception as e:
            log("final metrics failed: " + repr(e))
        stop_remote(st)
        verified = False
        for i in range(4):
            if spend(st) >= FORCE:
                break
            if pull(st, "final-%d" % (i + 1), check=True):
                verified = True
                break
            time.sleep(10)
        st["backup_verified"] = verified
    terminate_wait(st)
    publish_final(st)

def publish_final(st):
    p = RUN / "metrics_live.json"
    try:
        d = json.loads(p.read_text())
    except Exception:
        d = {}
    d.update({"instance_id": st["instance_id"], "status": st["status"], "spend_usd": round(spend(st), 3),
              "finish_reason": st.get("finish_reason"), "backup_verified": st.get("backup_verified"),
              "updated_at": time.time()})
    atomic(p, d)

def start_command(st) -> str:
    env = "env JOB_START_EPOCH=%d PRICE_PER_HOUR=%.2f STOP_USD=%.2f BASE_MODEL=Qwen/Qwen3-8B TOOLCALL_JOB_HOME=%s" % (
        int(time.time() - spend(st) / st["price_per_hour"] * 3600), st["price_per_hour"], 55.0,
        shlex.quote(str(Path(REMOTE).parent)))
    return "(cd %s && %s setsid python3 scripts/showcase/start_toolcall_detached.py start) < /dev/null" % (
        shlex.quote(REMOTE), env)


def job_status_command() -> str:
    return "cd %s && TOOLCALL_JOB_HOME=%s python3 scripts/showcase/start_toolcall_detached.py status < /dev/null" % (
        shlex.quote(REMOTE), shlex.quote(str(Path(REMOTE).parent)))


def read_start_reply(r) -> dict:
    lines = [x for x in (r.stdout or "").splitlines() if x.strip()]
    if r.returncode or not lines:
        raise RuntimeError("startup command rc=%s stdout=%s stderr=%s" % (
            r.returncode, (r.stdout or "")[-300:], (r.stderr or "")[-500:]))
    return json.loads(lines[-1])


def start_or_adopt(st) -> None:
    st["start_requested"] = True
    save(st)
    info = None
    try:
        info = read_start_reply(ssh(st, start_command(st), timeout=60))
    except Exception as e:
        log("startup command did not return normally: %s; checking remote job" % repr(e))
    attempts = 6
    for i in range(attempts):
        if info and info.get("started"):
            break
        if i or info is None:
            time.sleep(3)
        try:
            info = read_start_reply(ssh(st, job_status_command(), timeout=30))
        except Exception as e:
            log("startup status check %d failed: %s" % (i + 1, repr(e)))
            info = None
    if not info or not info.get("started"):
        raise RuntimeError("remote job did not start: " + json.dumps(info))
    st["job_started"] = True
    st["status"] = "running"
    st["remote_job_pid"] = info.get("pid")
    save(st)


def provision(st):
    """Return 'driver_old' if the instance must be replaced."""
    if st.get("job_started"):
        return "started"
    while True:
        if spend(st) >= STOP_WORK:
            raise RuntimeError("budget reached during provisioning")
        try:
            info = api("GET", "/instances/" + st["instance_id"])["data"]
            if info.get("ip"):
                st["ip"] = info["ip"]
            st["remote_status"] = info.get("status")
            save(st)
            if st.get("ip") and info.get("status") == "active":
                r = ssh(st, "nvidia-smi --query-gpu=name,driver_version --format=csv,noheader", timeout=40)
                if r.returncode == 0 and r.stdout.strip():
                    break
        except Exception as e:
            log("waiting for instance: " + type(e).__name__)
        if time.time() - st["launched_at"] > 1200:
            raise RuntimeError("instance did not become ready within 20 minutes")
        time.sleep(15)
    gpu = r.stdout.strip().splitlines()[0]
    driver = gpu.split(",")[-1].strip()
    st["gpu"] = gpu
    st["driver"] = driver
    save(st)
    log("GPU and driver: " + gpu)
    if int(driver.split(".")[0]) < 580:
        return "driver_old"

    remaining = max(60, int((FORCE - spend(st)) / st["price_per_hour"] * 3600))
    # A remote timer powers off the machine if the box supervisor is lost.
    cmd = "sudo shutdown -c >/dev/null 2>&1 || true; sudo shutdown -P +%d 'toolcall budget deadline' >/dev/null 2>&1; mkdir -p %s" % (
        remaining // 60 + 1, REMOTE)
    r = ssh(st, cmd, timeout=60)
    if r.returncode:
        log("remote preparation: " + r.stderr[-300:])
    bundle = BASE / "bundle.tgz"
    expected = sha(bundle)
    for attempt in range(3):
        with bundle.open("rb") as f:
            p = subprocess.run(["ssh", *ssh_opts(), "ubuntu@" + st["ip"],
                                "cat > ${TOOLCALL_JOB_HOME:-$HOME/showcase}/bundle.tgz"], stdin=f, capture_output=True, timeout=1200)
        r = ssh(st, "sha256sum ${TOOLCALL_JOB_HOME:-$HOME/showcase}/bundle.tgz", timeout=60)
        if p.returncode == 0 and r.stdout.split() and r.stdout.split()[0] == expected:
            break
        log("upload attempt %d failed" % (attempt + 1))
    else:
        raise RuntimeError("bundle upload failed")
    r = ssh(st, "tar -xzf ${TOOLCALL_JOB_HOME:-$HOME/showcase}/bundle.tgz -C %s" % REMOTE, timeout=300)
    if r.returncode:
        raise RuntimeError("bundle extraction failed: " + r.stderr[-500:])
    st["uploaded"] = True
    st["bundle_sha256"] = expected
    save(st)
    start_or_adopt(st)
    log("job started remote pid=%s" % st["remote_job_pid"])
    return "started"

def watchdog():
    while True:
        try:
            st = load()
            if st.get("status") == "terminated":
                # The main supervisor may be between terminating an old-driver instance and launching another.
                time.sleep(30)
                st = load()
                if st.get("status") == "terminated" and (st.get("final") or time.time() - st.get("terminated_at", 0) > 300):
                    return
                continue
            if spend(st) >= FORCE:
                log("watchdog terminating at spend %.2f" % spend(st))
                api("POST", "/instance-operations/terminate", {"instance_ids": [st["instance_id"]]})
            pid = int((RUN / "supervisor.pid").read_text())
            try:
                os.kill(pid, 0)
                alive = True
            except ProcessLookupError:
                alive = False
            if not alive:
                time.sleep(20)
                pid2 = int((RUN / "supervisor.pid").read_text())
                try:
                    os.kill(pid2, 0)
                    alive = True
                except ProcessLookupError:
                    alive = False
                if not alive:
                    log("watchdog restarting dead supervisor")
                    with (RUN / "supervisor.out").open("a") as f:
                        p = subprocess.Popen([sys.executable, str(RUN / "supervisor.py"), "run"], stdout=f,
                                             stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
                    (RUN / "supervisor.pid").write_text(str(p.pid))
        except Exception as e:
            log("watchdog error: " + repr(e))
        time.sleep(20)

def run():
    lock = (RUN / "supervisor.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (RUN / "supervisor.pid").write_text(str(os.getpid()))
    st = load()
    log("supervisor start pid=%d instance=%s cap=%.2f" % (os.getpid(), st["instance_id"], CAP))
    try:
        while True:
            st = load()
            if st.get("status") == "terminated":
                return
            result = provision(st)
            if result != "driver_old":
                break
            log("driver below 580; terminating before replacement")
            terminate_wait(st)
            history = list(st.get("history", [])) + [{"instance_id": st["instance_id"], "region": st["region"],
                                                       "driver": st.get("driver"), "reason": "driver below 580"}]
            if len(history) >= MAX_PROVISIONS:
                st["final"] = True
                st["finish_reason"] = "no instance with driver >= 580"
                save(st)
                publish_final(st)
                return
            st = launch(prior=st["spend_usd"], history=history, avoid=st.get("tried_regions", []))

        last_pull = 0.0
        last_done = set()
        dead = 0
        while True:
            st = load()
            s = spend(st)
            if s >= FORCE:
                log("force termination at %.2f" % s)
                st["finish_reason"] = "hard cap"
                terminate_wait(st)
                st["final"] = True
                save(st)
                publish_final(st)
                return
            if s >= STOP_WORK:
                finish(st, "budget reserve reached at %.2f" % s)
                break
            if (RUN / "STOP_REQUEST").exists():
                finish(st, "stop requested")
                break
            try:
                xs = active_instances()
                if not any(x["id"] == st["instance_id"] for x in xs):
                    st["terminated_at"] = time.time()
                    st["status"] = "terminated"
                    st["finish_reason"] = "instance no longer listed"
                    st["spend_usd"] = round(spend(st), 3)
                    save(st)
                    publish_final(st)
                    break
            except Exception as e:
                log("instance list failed: " + repr(e))
            try:
                d = collect(st)
            except Exception as e:
                log("collect failed: " + repr(e))
                d = None
            if d is not None:
                markers = set(d.get("markers", []))
                if "JOB_DONE" in markers:
                    finish(st, "job finished")
                    break
                if "JOB_STOPPED" in markers:
                    finish(st, "job stopped: " + json.dumps(d.get("stopped")))
                    break
                if st.get("job_started") and not d.get("job_running"):
                    dead += 1
                    if dead >= 3:
                        finish(st, "job process exited without finish marker")
                        break
                else:
                    dead = 0
                done = {m for m in markers if m.endswith((".done", ".skipped", ".early_stop"))}
                if time.time() - last_pull >= 180 or done != last_done:
                    # tag final-* forces checksum verification of every transferred file.
                    pull(st, "final-periodic" if done != last_done and any(m.endswith(".done") for m in done) else "periodic")
                    last_pull = time.time()
                    last_done = done
            elif time.time() - float(st.get("last_pull", st["launched_at"])) > 1200:
                finish(st, "instance unreachable for 20 minutes")
                break
            time.sleep(30)
    except Exception as e:
        log("supervisor error: " + repr(e) + "\n" + traceback.format_exc())
        st = load()
        if st.get("status") != "terminated":
            finish(st, "supervisor error: " + repr(e))
    st = load()
    if st.get("status") == "terminated":
        st["final"] = True
        save(st)

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "run"
    if mode == "launch":
        if (RUN / "instance.json").exists():
            raise SystemExit("instance state already exists; refusing another launch")
        launch()
    elif mode == "watchdog":
        watchdog()
    else:
        run()
