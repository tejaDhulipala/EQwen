#!/bin/zsh
# Meters several runs on one password. Only Apple powermetrics runs as administrator.
set -eu
cd "${0:A:h}/../../.work/math500"
umask 077
sessions=${1:-2}
print "EQwen: only Apple powermetrics runs as administrator."
print "Your approval stays active in this window until $sessions runs end, then it is cleared."
opts=(-i 50 -s cpu_power,gpu_power,ane_power,thermal -f plist -b 0 -a 0)
# The prompt times out after five minutes, so ask again until it succeeds.
until /usr/bin/sudo -v; do print 'Asking again.'; /bin/sleep 1; done
/usr/bin/sudo /usr/bin/powermetrics "${opts[@]}" -n 5 > probe.plist
print 'Samples saved. Leave this window open.'
exec ../venv/bin/python -c '
import os, signal, subprocess, sys, time
total, args = int(sys.argv[1]), ["/usr/bin/sudo", "-n", "/usr/bin/powermetrics", *sys.argv[2:]]
# The runner cannot stop a root process. Ctrl-C from this terminal can, so send that when a run ends.
# A handler, unlike SIG_IGN, is not inherited, so powermetrics still receives it.
ending = False
def interrupt(*_):
    if not ending:
        raise KeyboardInterrupt
signal.signal(signal.SIGINT, interrupt)
beat = 0
def keep():
    global beat
    if time.monotonic() - beat > 60:
        subprocess.run(["/usr/bin/sudo", "-n", "-v"], check=True)
        beat = time.monotonic()
try:
    for number in range(1, total + 1):
        print(f"Waiting for run {number} of {total}", flush=True)
        while not os.path.exists("power.fifo"):
            keep(); time.sleep(.2)
        fd = os.open("power.fifo", os.O_WRONLY)
        os.write(fd, (str(time.monotonic_ns())+"\n").encode())
        child = subprocess.Popen(args, stdout=fd)
        print(f"Measuring run {number} of {total}", flush=True)
        while child.poll() is None:
            time.sleep(1); keep()
            try:
                os.write(fd, b"")  # adds no bytes, fails once the reader has closed
            except BrokenPipeError:
                break
        ending = True
        if child.poll() is None:
            subprocess.run(["tmux", "send-keys", "-t", os.environ["TMUX_PANE"], "C-c"])
            try:
                child.wait(15)
            except subprocess.TimeoutExpired:
                print("Press Ctrl-C once to end this measurement.", flush=True)
                child.wait()
        os.close(fd); time.sleep(1); ending = False
    print("All runs measured.", flush=True)
finally:
    subprocess.run(["/usr/bin/sudo", "-k"])
' $sessions "${opts[@]}"
