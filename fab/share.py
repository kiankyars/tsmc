"""Take turns on the GPU with the other render project on this Mac (~/Developer/futures).
It already yields when a live PID sits in /tmp/futures_pause and holds /tmp/futures_gpu.lock while it renders.
This broker uses exactly that: our turn = we hold both; their turn = we hold neither. If only one side has work, it keeps the GPU.
    python -m fab.share [--mine 900] [--theirs 900]        state is in work/locks/turn.json"""
import argparse, fcntl, json, os, subprocess, sys, time
from .queue import LOCKS, TURN, WANT, BUSY, alive

LOCK, PAUSE, FARM = "/tmp/futures_gpu.lock", "/tmp/futures_pause", "/Users/kian/Developer/futures"


def pause_pid():
    try:
        return int(open(PAUSE).read())
    except (OSError, ValueError):
        return 0


def ours():
    """Our processes that wait for a turn or are using it."""
    n = 0
    for p in list(WANT.glob("*")):
        if p.name.isdigit() and alive(int(p.name)):
            n += 1
        else:
            p.unlink(missing_ok=True)
    return n


def theirs():
    """Does the other project have GPU work? Anything that has its lock file open, or a farm with frames left."""
    me = str(os.getpid())
    r = subprocess.run(["lsof", "-t", LOCK], capture_output=True, text=True).stdout.split()
    if [p for p in r if p != me]:
        return True
    if subprocess.run(["pgrep", "-f", "film/farm.py"], capture_output=True).returncode:
        return False
    try:
        for l in open(f"{FARM}/out/queue.txt"):
            a = l.split()
            if len(a) > 6 and l[0] != "#":
                d = f"{FARM}/{a[6]}"
                if any(not os.path.exists(f"{d}/f_{f:05d}.exr") for f in range(int(a[4]), int(a[5]))):
                    return True
    except OSError:
        pass
    return False


def pressure():
    """macOS memory pressure: 1 normal, 2 warning, 4 critical."""
    r = subprocess.run(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], capture_output=True, text=True).stdout
    return int(r) if r.strip().isdigit() else 1


def say(state, until=0, note=""):
    tmp = TURN.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(state=state, until=until, pid=os.getpid(), beat=time.time(), note=note)))
    tmp.replace(TURN)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--mine", type=float, default=900); ap.add_argument("--theirs", type=float, default=900)
    ap.add_argument("--first", type=float, default=0, help="seconds they still have when we start")
    ap.add_argument("--keep", action="store_true", help="an agreed long block: keep the GPU to the end of our turn, also through gaps in our work")
    a = ap.parse_args()
    LOCKS.mkdir(parents=True, exist_ok=True); WANT.mkdir(exist_ok=True)
    fl = os.open(LOCK, os.O_CREAT | os.O_RDWR, 0o644)
    busy = os.open(BUSY, os.O_CREAT | os.O_RDWR)
    t_theirs = time.time() + a.first; say("theirs", t_theirs)
    try:
        while True:
            # ---- their turn: wait until we want the GPU and they have had their time (or have nothing to do)
            while not (ours() and (time.time() >= t_theirs or not theirs())):
                say("theirs", t_theirs); time.sleep(1.0)
            if not alive(pause_pid()):
                open(PAUSE, "w").write(str(os.getpid()))
            log("asking for the GPU"); t_ask = time.time()
            while True:
                try:
                    fcntl.flock(fl, fcntl.LOCK_EX | fcntl.LOCK_NB); break
                except BlockingIOError:
                    if not alive(pause_pid()):
                        open(PAUSE, "w").write(str(os.getpid()))
                    # a long job of theirs cannot be paused half-way: after a minute, run one small preview at a time next to it
                    say("lite" if time.time() - t_ask > 60 and pressure() < 4 else "theirs", t_theirs, "finishing"); time.sleep(0.25)
            if not alive(pause_pid()):
                open(PAUSE, "w").write(str(os.getpid()))
            # ---- our turn
            t0 = time.time(); end = t0 + a.mine; idle = None; chk = 0.0; need = True
            log("our turn")
            while True:
                now = time.time()
                if now - chk > 5:
                    chk, need = now, theirs()
                if not alive(pause_pid()):
                    open(PAUSE, "w").write(str(os.getpid()))
                idle = None if ours() or a.keep else (idle or now)
                if need and (now > end or (idle and now - idle > 45)):
                    break
                if not need and idle and now - idle > 60:
                    break
                say("mine", end if need else now + 3600); time.sleep(0.5)
            say("closing", end)
            while True:                                 # let running jobs finish
                try:
                    fcntl.flock(busy, fcntl.LOCK_EX | fcntl.LOCK_NB); break
                except BlockingIOError:
                    say("closing", end); time.sleep(0.25)
            fcntl.flock(busy, fcntl.LOCK_UN)
            if pause_pid() == os.getpid():
                os.remove(PAUSE)
            fcntl.flock(fl, fcntl.LOCK_UN)
            t_theirs = time.time() + min(a.theirs, max(600, 1.0 * (time.time() - t0)))    # a short turn of ours is followed by a shorter one of theirs
            log(f"their turn (we had {time.time() - t0:.0f}s)")
    finally:
        if pause_pid() == os.getpid():
            os.remove(PAUSE)
        TURN.unlink(missing_ok=True)


if __name__ == "__main__":
    import signal
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    main()
