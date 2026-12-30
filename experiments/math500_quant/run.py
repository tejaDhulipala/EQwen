"""One sequential, power-gated evaluation. Run from the repository root."""
import argparse
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import plistlib
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
import traceback
import psutil
from decode import Engine, SAMPLE, DEBUG_PATH, BITS, WEIGHTS
from meter_check import alignment
from power import Meter, Thermal, now, SECOND, parse

HERE = Path(__file__).resolve().parent
WORK = Path(".work/math500")
RESULTS = Path(f"results/math500_mlx_{BITS}bit")
MODEL = WORK/f"qwen_{BITS}bit"
TOTAL = 100  # first questions of the same frozen order
COMMAND = "/usr/bin/powermetrics -i 50 -s cpu_power,gpu_power,ane_power,thermal -f plist -b 0 -a 0"
SOURCE = ["run.py", "decode.py", "power.py", "report.py", "requirements.lock",
          "meter.command", "meter_check.py", "PROTOCOL.md", "order.csv"]


def utc():
    return datetime.now(timezone.utc).isoformat()


def stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def hashfile(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def save(path, data, replace=False):
    if not replace and path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix(".writing")
    with tmp.open("w", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        f.write("\n")
        f.flush()
        if not replace:
            os.fsync(f.fileno())
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def capture(*cmd):
    return subprocess.check_output(cmd, text=True).strip()


def memory():
    v = psutil.virtual_memory()
    return dict(rss_bytes=psutil.Process().memory_info().rss, available_bytes=v.available,
                used_percent=v.percent, swap_bytes=psutil.swap_memory().used,
                free_disk_bytes=shutil.disk_usage(".").free)


def prepare():
    paths = [HERE/x for x in SOURCE] + [WORK/"test.jsonl"] + sorted(MODEL.glob("*"))
    hashes = {f.name:hashfile(f) for f in paths if f.is_file()}
    expected = {
        "test.jsonl":"35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132",
        "order.csv":"02e86d55243c76cff1bcad849bbfd81bd69001fd1cea625933735136c5917b89",
        "model.safetensors":WEIGHTS[1],
        "tokenizer.json":"aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"}
    for key, value in expected.items():
        require(hashes[key] == value, "Hash mismatch for " + key)
    require(sys.version_info[:3] == (3,13,5), "Python version drift")
    for line in (HERE/"requirements.lock").read_text().splitlines():
        name, pin = line.split("==")
        require(version(name) == pin, name+" version drift")
    items = []
    dataset = [json.loads(line) for line in (WORK/"test.jsonl").read_text().splitlines()]
    with (HERE/"order.csv").open(newline="") as f:
        for pos, row in enumerate(csv.DictReader(f), 1):
            idx = int(row["source_row_zero_based"])
            item = dataset[idx]
            uid = item["unique_id"]
            require(pos == int(row["position"]) and row["unique_id"] == uid and
                    row["order_key"] == digest("eqwen-math500-v1|42|"+uid), "Order mismatch")
            items.append(dict(position=pos, source_row_zero_based=idx, unique_id=uid, replicate=0,
                              seed=int(digest("eqwen-decode-v1|42|0|"+uid)[:8],16),
                              question=item["problem"], level=item["level"], subject=item["subject"],
                              has_asy="[asy]" in item["problem"]))
    require(len({x["unique_id"] for x in items}) == len(items) == 500, "Incomplete order")
    return hashes, items[:TOTAL]


def probe():
    raw = (WORK/"probe.plist").read_bytes()
    samples = [plistlib.loads(x.strip()) for x in raw.split(b"\0") if x.strip()]
    require(len(samples) == 5, "Need five powermetrics samples from meter.command")
    for obj in samples:
        require(0 < int(obj["elapsed_ns"]) <= SECOND, "Invalid probe cadence")
        parse(obj)
    return raw


def setup(session, hashes, items, parent):
    code = session/"snapshot"
    code.mkdir()
    for name in SOURCE:
        shutil.copyfile(HERE/name, code/name)
        require(hashfile(code/name) == hashes[name], "File changed during setup")
    shutil.copyfile(MODEL/"tokenizer_config.json",code/"tokenizer_config.json")
    (code/"changes.patch").write_text(capture("git","diff","HEAD","--","experiments/math500_quant"))
    return dict(schema=1, protocol="v1", purpose=f"Qwen3-0.6B {BITS}-bit, first {TOTAL} of MATH-500 order",
                utc=utc(), session_id=session.name, run_id=session.parents[1].name, parent=parent,
                argv=[sys.executable,*sys.argv], git_head=capture("git","rev-parse","HEAD"),
                git_status=capture("git","status","--short"), hashes=hashes, memory=memory(),
                ordered_ids=[i["unique_id"] for i in items], seeds=[i["seed"] for i in items],
                system=capture("sw_vers"), cpu=capture("sysctl","hw.model","machdep.cpu.brand_string",
                                                       "hw.memsize","hw.physicalcpu","hw.logicalcpu"),
                pmset=capture("pmset","-g","custom"), power_source=capture("pmset","-g","batt"),
                sampling=SAMPLE, sampling_sha256=digest(json.dumps(SAMPLE,sort_keys=True)),
                log_token_confidence=False, log_token_entropy=False, meter_command=COMMAND,
                environment={k:os.environ.get(k) for k in ("HF_HUB_OFFLINE","TOKENIZERS_PARALLELISM","EQWEN_BITS")},
                sleep_prevention="caffeinate -i")


class Session:
    def __init__(self, run, hashes, items):
        self.run = run
        self.path = run/"sessions"/stamp()
        prior = sorted((run/"sessions").glob("*"))
        self.parent = prior[-1].name if prior else None
        self.items = items
        self.n = self.applied = 0
        self.attempts = {}
        if prior:
            require(read(run/"manifest.json")["hashes"] == hashes, "Resume hash mismatch")
        for directory in prior:
            require((directory/"session.json").exists(), "Recover interrupted journal first")
            for file in sorted((directory/"trials").glob("*.json")):
                row = read(file)
                pos = row["position"]
                require(pos == self.n+1 and items[pos-1]["unique_id"] == row["unique_id"],
                        "Previous prefix not contiguous")
                self.attempts[pos] = row["attempt"]
                self.applied += int(row["forced"])
                self.n += int(not row["partial"])
                require(row["partial"] or row["measurements"]["valid"], "Incomplete energy series")
        require(self.n < TOTAL, "Already complete")
        (self.path/"trials").mkdir(parents=True)
        self.initial = self.n
        self.started = now()
        self.started_utc = utc()
        self.scoring = self.ended = self.stop = self.fault = self.current = self.meter = None
        self.sequence = 0
        self.lock = threading.RLock()
        self.events = (self.path/"events.jsonl").open("x",buffering=1)
        self.forces = (self.path/"interventions.jsonl").open("x",buffering=1)
        self.stage = "setup"
        self.signal = None
        self.meta = dict(start_utc=self.started_utc, setup_start_ns=self.started,
                         session_id=self.path.name, parent=self.parent, windows={})
        self.manifest = setup(self.path, hashes, items, self.parent)
        self.thermal = Thermal(self.emit)
        self.emit("resume" if prior else "session_start", memory=memory())
        self.status()

    def emit(self, kind, **fields):
        with self.lock:
            self.sequence += 1
            data = dict(seq=self.sequence, utc=utc(), time_ns=now(), kind=kind,
                        session_id=self.path.name, run_id=self.run.name)
            if self.current:
                data.update(self.current)
            data.update(fields)
            line = json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n"
            self.events.write(line)
            if kind in ("force_requested","force_applied"):
                self.forces.write(line)
                os.fsync(self.forces.fileno())
                if kind == "force_applied":
                    self.applied += 1

    def status(self, stage=None):
        with self.lock:  # the watchdog thread also writes this file
            if stage:
                self.stage = stage
            t = now()
            elapsed = ((self.ended or t)-self.scoring)/SECOND if self.scoring else 0
            d = dict(start_utc=self.started_utc, update_utc=utc(), time_ns=t,
                     elapsed_s=elapsed, setup_inclusive_s=(t-self.started)/SECOND,
                     completed=self.n, state=self.stage, current=self.current,
                     questions_hour=3600*(self.n-self.initial)/elapsed if elapsed else None,
                     force_events=self.applied, meter_ok=bool(self.meter and self.meter.ends
                                                             and not self.meter.error),
                     next_id=self.items[self.n]["unique_id"] if self.n<TOTAL else None,
                     stop=self.stop, fault=self.fault, session=self.path.name)
            save(self.run/"status.json",d,replace=True)
            self.last_status = t
            if stage:
                print(self.stage, self.n, "finished,", round(elapsed,1), "s", flush=True)

    def control(self):
        if self.signal or (self.path/"STOP_NOW").exists() or (self.path/"STOP").exists():
            immediate = self.signal=="now" or (self.path/"STOP_NOW").exists()
            if self.stop is None or immediate and not self.stop["immediate"]:
                t = now()
                self.stop = dict(time_ns=t, utc=utc(), immediate=immediate, completed=self.n,
                                 elapsed_s=(t-self.scoring)/SECOND if self.scoring else 0,
                                 in_flight=dict(self.current) if self.current else None)
                self.emit("stop_request", **self.stop)
                self.status("stopping")
        return bool(self.stop and self.stop["immediate"])

    def check(self):
        self.meter.check()
        if now()-self.last_status > 20*SECOND:
            require(shutil.disk_usage(".").free > 2_000_000_000, "Low disk space")
            self.status()

    def watchdog(self, done):
        while not done.wait(1):
            if self.current and now()-self.progress > 120*SECOND:
                self.fault = "No token progress for 120 seconds"
                self.emit("stall", error=self.fault)
                self.status("paused")
                os.kill(os.getpid(),signal.SIGUSR1)
                break
            if now()-self.last_status > 50*SECOND:
                self.status()

    def window(self, name, t0, t1):
        result = dict(start_ns=t0, end_ns=t1, **self.meter.measure(t0,t1))
        self.meta["windows"][name] = result
        self.emit(name+"_end", measurement=result)
        return result

    def idle(self, name, seconds):
        self.status(name)
        self.emit(name+"_start")
        start = now()
        while now()-start < seconds*SECOND:
            self.check()
            if name != "final_idle" and (self.control() or self.stop):
                raise InterruptedError("Stopped before scoring")
            time.sleep(.1)
        return self.window(name,start,now())

    def preflight(self):
        self.status("waiting_for_powermetrics")
        (WORK/"meter.finished").unlink(missing_ok=True)
        self.meter = Meter(self.path/"telemetry", WORK/"power.fifo")
        self.meter.wait(now(), timeout=600)  # sudo may prompt again
        self.meter.wait(now())
        self.meta.update(start_ns=now(), meter=self.meter.info)
        self.emit("meter_ready", **self.meter.info)
        idle = self.idle("initial_idle",30)
        require(idle["gross_j"]>0 and idle["coverage"]==1, "Missing idle energy")
        self.status("clock_alignment")
        aligned = alignment(self.meter)
        self.meta["clock_alignment"] = aligned
        self.emit("clock_alignment", **{k:v for k,v in aligned.items() if k != "pulses"})
        require(aligned["passed"], "Power readings misaligned with known GPU pulses")
        self.status("load")
        self.emit("load_start")
        t = now()
        self.model = Engine(MODEL)
        self.window("load", t, now())
        lengths = [len(self.model.prompt(x["question"])[2]) for x in self.items]
        self.manifest.update(engine=self.model.info, prompt_lengths=lengths, meter=self.meter.info)
        if self.parent:
            original = read(self.run/"manifest.json")
            for key in ("packages","sampler_sha256","parameter_dtypes","device","cache_dtype"):
                require(self.model.info[key]==original["engine"][key], "Resume drift in "+key)
        self.status("synthetic_preflight")
        self.emit("warmups_start")
        start = now()
        def measure(a,b):
            self.check()
            if self.control() or self.stop:
                raise InterruptedError("Stopped during preflight")
            row = self.meter.measure(a,b)
            self.emit("synthetic_window", start_ns=a, end_ns=b, measurement=row)
            return row
        try:
            test = self.model.preflight(measure)
        finally:
            if DEBUG_PATH.exists():
                shutil.copyfile(DEBUG_PATH,self.path/"preflight.json")
        self.window("warmups",start,now())
        rows = [row for group in test["comparison"] for row in group["rows"]]
        active_gpu = statistics.median(row["measurement"]["gpu_w"] for row in rows)
        require(active_gpu > idle["gpu_w"]+.05, "No GPU response to synthetic inference")
        require(statistics.median(row["mean_w"] for row in rows)>idle["mean_w"],
                "Synthetic workload did not increase measured power")
        self.manifest.update(active_gpu_w=active_gpu, idle_gpu_w=idle["gpu_w"])
        for name in SOURCE:
            require(hashfile(HERE/name)==self.manifest["hashes"][name],"Source drift "+name)
        save(self.path/"manifest.json",self.manifest)
        if not self.parent:
            save(self.run/"manifest.json",self.manifest)
        self.meta["manifest_sha256"] = hashfile(self.path/"manifest.json")
        before = self.idle("resident_idle",60)
        require(before["gross_j"]>0 and active_gpu > before["gpu_w"], "Resident idle failed")
        require(self.thermal.update()=="nominal","Thermal state not nominal")
        self.meter.wait(now())
        self.check()

    def checkpoint(self, kind, **fields):
        c = self.current
        for key in ("reasoning_ids","answer_ids"):
            ids = fields.pop(key)
            fields[key+"_delta"] = ids[len(self.ids[key]):]
            self.ids[key] = ids
            c[key.replace("_ids","_tokens")] = len(ids)
        c["phase"] = fields["phase"]
        c["tokens_s"] = (c["reasoning_tokens"]+c["answer_tokens"])*SECOND/max(1,now()-c["start_ns"])
        if kind == "force_applied":
            self.forced = True
        if "force_id" in fields:
            self.force_id = fields["force_id"]
        self.emit(kind, **fields)
        if kind != "checkpoint" or now()-self.last_status > 3*SECOND:
            self.status()

    def abort(self):
        t = now()
        if t-self.progress > 120*SECOND:
            self.fault = "120-second token stall"
        self.progress = t
        try:
            self.check()
        except Exception as e:
            self.fault = str(e)
        return self.control() or bool(self.fault)

    def telemetry(self, row, before, after):
        start,end = row["start_ns"],row["end_ns"]
        m = row["measurements"] = dict(valid=False, gross_j=None, memory_before=before,
                memory_after=after, **self.thermal.summary(start,end))
        row["intervals"] = []
        for key in ("phases","phase_durations_ns","phase_tokens","model_window_ns","ttft_ns",
                    "time_to_first_answer_ns","answer_ttft_ns","peak_active_memory_bytes"):
            m[key] = row.get(key)
        m.update(self.meter.measure(start,end))
        if m["gross_j"]<=0:
            m.update(valid=False,gross_j=None)
            raise ValueError("Zero request energy")
        m["phase_energy"] = {}
        for name,(a,b) in row["phases"].items():
            if a>=b:
                continue
            m["phase_energy"][name] = self.meter.measure(a,b)
            m[name+"_tokens_s"] = row["phase_tokens"].get(name,0)*SECOND/(b-a)
        previous = {}
        for cp in row["checkpoints"]:
            phase = cp["phase"]
            a = previous.get(phase, row["phases"][phase][0])
            b = previous[phase] = cp["time_ns"]
            reading = self.meter.measure(a,b)
            row["intervals"].append(dict(phase=phase, context_length=cp["context_length"]-128,
                start_ns=a, end_ns=b, elapsed_session_s=(a-self.meta["start_ns"])/SECOND,
                tokens=128, tokens_s=128*SECOND/(b-a), j_per_token=reading["gross_j"]/128,
                **reading))

    def trial(self):
        self.check()
        item = self.items[self.n]
        before = memory()
        if self.control() or self.stop:
            return
        self.ids = dict(reasoning_ids=[],answer_ids=[])
        self.forced, self.force_id = False, None
        self.progress = now()
        self.current = {k:item[k] for k in ("position","unique_id","seed","replicate")}
        self.current.update(attempt=self.attempts.get(self.n+1,0)+1,
                            phase="prompt",start_ns=now(),reasoning_tokens=0,answer_tokens=0)
        c = self.current
        self.status("running")
        self.emit("trial_start", **item, memory=before)
        self.thermal.update()
        self.progress = now()
        try:
            result = self.model.run(item["question"],item["seed"],self.checkpoint,self.abort)
        except Exception:
            self.fault = traceback.format_exc()
            result = dict(**self.ids, forced=self.forced, force_id=self.force_id, partial=True,
                          reasoning=self.model._decode(self.ids["reasoning_ids"]),
                          response=self.model._decode(self.ids["answer_ids"]), phases={},
                          checkpoints=[], transition="interrupted", finish_reason="interrupted",
                          start_ns=c["start_ns"], end_ns=now())
        self.thermal.update()
        after = memory()
        row = dict(item, run_id=self.run.name,session_id=self.path.name,attempt=c["attempt"],
                   retry=c["attempt"]>1,sampling_hash=self.manifest["sampling_sha256"])
        row.update(result)
        row["elapsed_s"]=(row["end_ns"]-row["start_ns"])/SECOND
        try:
            self.telemetry(row,before,after)
        except Exception:
            row["measurements"].update(valid=False,gross_j=None)
            self.fault = (self.fault or "")+traceback.format_exc()
        row["exception"]=self.fault
        filename = f"{self.n+1:03d}-{c['attempt']:03d}.json"
        save(self.path/"trials"/filename,row)
        self.emit("trial_saved", file=filename, partial=row["partial"], exception=self.fault)
        os.fsync(self.events.fileno())
        self.n += int(not row["partial"])
        self.current = None
        self.status("saved")
        if row["partial"] and not self.stop and not self.fault:
            raise RuntimeError("Unexpected interruption")


    def finish(self):
        if self.scoring:
            self.ended = now()
            if self.stop:
                self.stop["overrun_s"]=(self.ended-self.stop["time_ns"])/SECOND
            self.meta.update(scoring_start_ns=self.scoring, scoring_end_ns=self.ended,
                             scoring_elapsed_s=(self.ended-self.scoring)/SECOND)
            if not self.meter.error:
                self.idle("final_idle",60)
        if "start_ns" in self.meta and not self.meter.error:
            a,b = self.meta["start_ns"],now()
            session = self.meter.measure(a,b)
            self.meter.wait(b+160_000_000)
            self.meta.update(end_ns=b, elapsed_s=(b-a)/SECOND, session_j=session["gross_j"],
                             full_session=session)
            durations = list(self.meter.data.columns["elapsed_ns"])
            lags = list(self.meter.data.columns["lag_ns"])
            self.meta.update(samples=len(durations), median_interval_ns=statistics.median(durations),
                             max_interval_ns=max(durations), long_intervals=sum(d>150_000_000 for d in durations),
                             late_samples=sum(x>150_000_000 for x in lags), min_lag_ns=min(lags),max_lag_ns=max(lags),
                             drift_ns=min(lags[-40:])-min(lags[:40]))
        windows = self.meta["windows"]
        if "final_idle" in windows:
            first,last = windows["resident_idle"],windows["final_idle"]
            idle_w = SECOND*(first["gross_j"]+last["gross_j"])/(first["duration_ns"]+last["duration_ns"])
            self.meta.update(idle_w=idle_w, idle_drift_w=last["mean_w"]-first["mean_w"])

    def execute(self):
        def handle(signum, frame):
            self.signal = "now" if signum==signal.SIGINT else "stop"
        def stall(signum, frame):
            raise TimeoutError("120 second inference stall")
        signal.signal(signal.SIGUSR1,stall)
        signal.signal(signal.SIGINT,handle)
        signal.signal(signal.SIGTERM,handle)
        signal.signal(signal.SIGHUP,handle)  # lost terminal: finish the question and stop
        done = threading.Event()
        watchdog = threading.Thread(target=self.watchdog,args=(done,),daemon=True)
        watchdog.start()
        try:
            (self.path/"probe.plist").write_bytes(probe())
            self.preflight()
            self.scoring = now()
            self.emit("scoring_start", memory=memory())
            while self.n<TOTAL and not self.stop and not self.fault:
                self.trial()
        except Exception:
            self.fault = traceback.format_exc()
        try:
            self.finish()
        except Exception:
            self.fault = (self.fault or "")+traceback.format_exc()
        finally:
            done.set()
            watchdog.join()
            if self.meter:
                if self.stop or self.n == TOTAL:
                    (WORK/"meter.finished").touch()
                self.meter.close()
            self.thermal.close()
        if self.fault:
            self.emit("error",error=self.fault)
            print(self.fault)
        self.meta.update(stop=self.stop, fault=self.fault, end_utc=utc(), completed=self.n,
                         completed_session=self.n-self.initial, last_position=self.n,
                         next_id=self.items[self.n]["unique_id"] if self.n<TOTAL else None,
                         memory_end=memory(), force_events=self.applied)
        save(self.path/"session.json", self.meta)
        self.emit("session_end", **self.meta)
        self.status("paused" if self.fault else "stopped" if self.stop else "complete")
        if self.scoring and (self.stop or self.n==TOTAL) and not self.fault:
            from report import report
            self.emit("grading_start")
            report(self.run)
            self.emit("grading_end")
        self.events.close()
        self.forces.close()
        return int(bool(self.fault))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume",type=Path)
    parser.add_argument("--check",action="store_true",help="Check pinned files and meter probe only")
    args = parser.parse_args()
    with (WORK/"runner.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        hashes,items = prepare()
        probe()
        if args.check:
            print("Verified artifacts, dependencies, order and probe. No scored inference.")
            return 0
        run = args.resume or RESULTS/stamp()
        if args.resume:
            require((run/"manifest.json").exists(),"Missing run manifest")
        else:
            run.mkdir(parents=True)
        print(run, flush=True)
        return Session(run, hashes, items).execute()


if __name__ == "__main__":
    sys.exit(main())

