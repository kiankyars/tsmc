"""One GPU, many jobs: a slot limits memory use, a lock serialises rendering, and fab/share.py splits the GPU with the other project on this Mac."""
import contextlib, fcntl, json, os, random, shutil, signal, sys, time
from pathlib import Path

WORK = Path(__file__).resolve().parent.parent / "work"

LOCKS = WORK / "locks"
TURN, WANT, BUSY = LOCKS / "turn.json", LOCKS / "want", LOCKS / "busy"
SLOTS = 2
_started = [0.0]
FINAL = os.environ.get("FAB_FINAL") == "1"               # a job of fab/farm.py
MAX_WAIT = 540          # an agent's shell call ends at 600 s, so give up politely before that


def alive(pid):
    try:
        os.kill(pid, 0); return pid > 0
    except (OSError, ValueError):
        return False


def turn_state():
    """{'state': 'mine' | 'theirs' | 'lite' | 'closing', ...}, or None when no broker is running."""
    try:
        s = json.loads(TURN.read_text())
        return s if time.time() - s["beat"] < 20 and alive(s["pid"]) else None
    except (OSError, ValueError, KeyError):
        return None


def turn_over():
    s = turn_state()
    return bool(s) and s["state"] != "mine"


def step_aside():
    """For long runs: our turn is over, or we have rendered for 100 seconds and somebody's small preview has been waiting for 25."""
    if turn_over():
        return True
    if FINAL and ((WORK / "STOP").exists() or shutil.disk_usage(WORK).free < 6e9):
        return True
    _started[0] = _started[0] or time.time()             # first call: the scene is built, rendering begins
    if time.time() - _started[0] < float(os.environ.get("FAB_STINT", 100)):
        return False
    for p in WANT.glob("[0-9]*"):
        with contextlib.suppress(OSError, ValueError):
            if p.read_text() == "preview" and time.time() - p.stat().st_mtime > 25 and alive(int(p.name)):
                return True
    return False


def tight():
    """Little disk left means that the machine is swapping: then no second scene is loaded beside one that is already there."""
    if shutil.disk_usage(WORK).free > 9e9:
        return False
    for p in WANT.glob("[0-9]*"):
        with contextlib.suppress(OSError, ValueError):
            if p.name != str(os.getpid()) and p.read_text() == "running" and alive(int(p.name)):
                return True
    return False


def lend():
    """Only for the final render: give the GPU to whoever waits for it, keep the scene, come back. False: end the run instead."""
    if not FINAL or turn_over() or (WORK / "STOP").exists():
        return False
    _started[0] = 0.0; time.sleep(1.5)
    while shutil.disk_usage(WORK).free < 7.5e9 and not turn_over() and not (WORK / "STOP").exists():
        time.sleep(5)
    return True


def finals_on():
    """Is fab/farm.py at work? It writes its process number there."""
    with contextlib.suppress(OSError, ValueError):
        return alive(int((LOCKS / "farm").read_text()))
    return False


def _me():
    """Which shot this job belongs to, as far as the command line tells."""
    return next((a for a in sys.argv[1:3] if (WORK.parent / "shots" / f"{a}.py").exists()), "")


def my_go():
    """While the final film renders, previews of the shots that are due first (work/locks/first, one name after the other) have a head start of 75 s per place; whoever waits long still gets in."""
    try:
        order = (LOCKS / "first").read_text().split()
    except OSError:
        return True
    now, best, mine = time.time(), None, None
    for p in (LOCKS / "who").glob("[0-9]*"):
        with contextlib.suppress(OSError, ValueError):
            shot, since = p.read_text().split("|"); pid = int(p.name)
            if not alive(pid):
                p.unlink(missing_ok=True); continue
            kind = (WANT / p.name).read_text()
            if kind == "running":
                continue
            rank = next((i for i, n in enumerate(order) if shot.startswith(n)), len(order))
            v = rank * 75 + (120 if kind == "batch" else 0) - (now - float(since))
            if pid == os.getpid():
                mine = v
            best = v if best is None else min(best, v)
    return mine is None or mine <= best


def note():
    """A word from the director to whoever works on this shot, printed after every run: work/notes/SHOT.txt"""
    with contextlib.suppress(OSError, IndexError):
        print("[director]", (WORK / "notes" / f"{sys.argv[2]}.txt").read_text().strip(), flush=True)


def _too_long(t, limit):
    if limit and time.time() - t > limit:
        s = turn_state() or {"state": "mine"}
        when = time.strftime("%H:%M:%S", time.localtime(s.get("until", time.time())))
        print(f"[queue] The GPU is still busy ({'the other render project has its turn until about ' + when if s['state'] != 'mine' else 'other shots are rendering'}). "
              "Nothing is wrong. Carry on with code or measurements that need no render, then run this again.", flush=True)
        (WANT / str(os.getpid())).unlink(missing_ok=True); note()
        os._exit(75)


@contextlib.contextmanager
def _hold(path, wait_msg=None):
    LOCKS.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_RDWR)
    t = time.time()
    fcntl.flock(fd, fcntl.LOCK_EX)
    if wait_msg and time.time() - t > 5:
        print(f"[queue] waited {time.time() - t:.0f}s for {wait_msg}", flush=True)
    try:
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN); os.close(fd)


@contextlib.contextmanager
def slot(limit=MAX_WAIT, light=True, batch=False):
    """At most SLOTS scenes in memory at once, and only while it is our turn on the GPU."""
    WANT.mkdir(parents=True, exist_ok=True)
    want = WANT / str(os.getpid()); want.write_text("batch" if batch else "preview")
    (LOCKS / "who").mkdir(exist_ok=True); who = LOCKS / "who" / str(os.getpid()); who.write_text(f"{_me()}|{time.time()}")
    final = FINAL                                             # the farm's own jobs: a place of their own, and beside them only one preview at a time
    fds = [os.open(LOCKS / n, os.O_CREAT | os.O_RDWR) for n in (["slotF"] if final else [f"slot{i}" for i in range(SLOTS)])]
    busy = os.open(BUSY, os.O_CREAT | os.O_RDWR)
    lite = os.open(LOCKS / "lite", os.O_CREAT | os.O_RDWR)
    t, got = time.time(), None
    try:
        while got is None:
            if tight() or (finals_on() and not final and not my_go()):
                _too_long(t, limit); time.sleep(.6 + random.random()); continue
            for fd in fds if final or finals_on() else random.sample(fds, len(fds)):
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB); got = fd; break
                except BlockingIOError:
                    pass
                if finals_on() and not final:
                    _too_long(t, limit); time.sleep(0.3 + random.random() * 0.3); break
            else:
                _too_long(t, limit); time.sleep(0.3 + random.random() * 0.3)
        while True:
            s = turn_state()
            if s is None or s["state"] == "mine":
                fcntl.flock(busy, fcntl.LOCK_SH)
                s = turn_state()
                if s is None or s["state"] == "mine":
                    break
                fcntl.flock(busy, fcntl.LOCK_UN)
            elif s["state"] == "lite" and light:            # overdue turn: one small preview at a time beside the other project
                try:
                    fcntl.flock(lite, fcntl.LOCK_EX | fcntl.LOCK_NB); break
                except BlockingIOError:
                    pass
            _too_long(t, limit); time.sleep(0.3)
        if time.time() - t > 5:
            print(f"[queue] waited {time.time() - t:.0f}s for a turn", flush=True)
        want.write_text("running")
        yield
    finally:
        for fd in (*fds, busy, lite):
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN); os.close(fd)
        want.unlink(missing_ok=True); who.unlink(missing_ok=True)


def gpu():
    return _hold(LOCKS / "gpu", "the GPU")


def time_limit(sec, what):
    def boom(*_):
        print(f"[queue] STOPPED: {what} ran over {sec}s. Use a lower --scale/--spp, a --crop, or fewer frames.", flush=True)
        (WANT / str(os.getpid())).unlink(missing_ok=True)
        os._exit(3)
    signal.signal(signal.SIGALRM, boom)
    signal.alarm(int(sec))
