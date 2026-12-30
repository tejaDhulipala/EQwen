#!/bin/zsh
set -eu
cd "${0:A:h}/../../.work/math500"
umask 077
print 'EQwen: only Apple powermetrics runs as administrator. Authenticate in Terminal.'
opts=(-i 50 -s cpu_power,gpu_power,ane_power,thermal -f plist -b 0 -a 0)
/usr/bin/sudo /usr/bin/powermetrics "${opts[@]}" -n 5 > probe.plist
print 'Samples saved. Leave this window open. Ctrl-C stops the helper.'
while [[ ! -p power.fifo ]]; do /bin/sleep 1; done
print 'Starting energy measurement. Authenticate again here if requested.'
/usr/bin/sudo -v
# One session per launch. powermetrics keeps running after its reader closes and
# only root or Ctrl-C can stop it, so the unprivileged wrapper says when to do that.
# Its timestamp precedes sudo and is a sanity check, not the clock anchor.
exec ../venv/bin/python -c '
import os, subprocess, sys, time
args = ["/usr/bin/sudo", "-n", "/usr/bin/powermetrics", *sys.argv[1:]]
fd = os.open("power.fifo", os.O_WRONLY)
os.write(fd, (str(time.monotonic_ns())+"\n").encode())
child = subprocess.Popen(args, stdout=fd)
try:
    while child.poll() is None:
        time.sleep(1)
        try:
            os.write(fd, b"")  # adds no bytes, fails once the reader has closed
        except BrokenPipeError:
            break
    print("Session over. Press Ctrl-C, then rerun this helper before another session.", flush=True)
    child.wait()
except KeyboardInterrupt:
    child.wait()
' "${opts[@]}"
