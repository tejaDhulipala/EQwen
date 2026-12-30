"""Run via sudo in a dedicated tmux window: quiet.py [HOURS] [KEEP_PID ...].
Pause selected apps for HOURS (default 8). KEEP_PIDs, e.g. the live Claude session, are never paused."""
import os, signal, subprocess, sys, time
from pathlib import Path

if os.geteuid() != 0:
    raise SystemExit("Needs sudo for cross-account signals.")
paused = {}
start = time.time()
HOURS = float(sys.argv[1]) if len(sys.argv) > 1 else 8.0
KEEP = {int(x) for x in sys.argv[2:]}
assert 0 < HOURS <= 16
deadline = start + HOURS * 3600
def finish(*_):
    raise SystemExit
for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
    signal.signal(sig, finish)

def processes():
    lines = subprocess.check_output(['/bin/ps','-A','-o','pid=,user=,stat=,lstart=,comm='],text=True)
    for line in lines.splitlines():
        parts = line.split(None,8)
        if len(parts) != 9:
            continue
        pid, user, stat, *rest = parts
        name = rest[-1]
        if user not in ('abdh','tejadhulipala') or int(pid) in KEEP:
            continue
        if (name.startswith(('/Applications/Firefox.app/', '/Applications/Spotify.app/',
                             '/Applications/AltTab.app/', '/Applications/Signal.app/',
                             f'/Users/{user}/Library/Application Support/Steam/',
                             f'/Users/{user}/.local/share/claude/versions/',
                             f'/Users/{user}/.claude/remote/ccd-cli/'))
            or Path(name).name in ('adb','claude','copilot-runtime','photoanalysisd','mediaanalysisd')):
            yield int(pid), (user,tuple(rest)), stat

try:
    candidates = {p:key for p,key,stat in processes() if 'T' not in stat}
    for p,key,stat in processes():
        if candidates.get(p) == key and 'T' not in stat:
            try:
                paused[p] = key
                os.kill(p,signal.SIGSTOP)
                print('Paused',p,key[0],Path(key[1][-1]).name,flush=True)
            except ProcessLookupError:
                paused.pop(p,None)
    print('READY',len(paused),'resume at',time.ctime(deadline),'Ctrl-C to resume early',flush=True)
    while time.time() < deadline:
        time.sleep(min(30,max(0,deadline-time.time())))
finally:
    for sig in (signal.SIGHUP,signal.SIGINT,signal.SIGTERM):
        signal.signal(sig,signal.SIG_IGN)
    for p,key,stat in processes():
        if paused.get(p)==key:
            try:
                os.kill(p,signal.SIGCONT)
                print('Resumed',p,flush=True)
            except ProcessLookupError:
                pass
