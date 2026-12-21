"""Resource monitoring for one adapter run; run.py calls run_monitored() and writes the result to runtime.json.

* wall time: from just before the launch until the launched process is reaped (os.wait4),
  so it includes interpreter start-up, loading and preprocessing;
* peak RSS: sampled every ``interval`` s, summed over the whole process tree
  (the launched process and all descendants, incl. orphans that were re-parented);
* peak GPU memory: ``nvidia-smi --query-compute-apps=pid,used_memory,gpu_uuid`` summed over
  the PIDs of the tree (the CUDA context is included, as nvidia-smi reports it);
* kernel cross-checks from wait4 rusage: max RSS of the largest single process (not sampled,
  so it catches spikes shorter than the poll interval; peak_rss_mib is floored at it) and
  user/sys CPU time;
* host/hardware info: GPU model, CPU model, host, driver;
* contention: host load average (os.getloadavg, every sample), other runner jobs on the
  host (``run.py --method`` processes, every ``jobs_every_s``) and co-tenant GPU processes on the job's GPU
  (compute apps that are not in the job's tree, from the same nvidia-smi call), so a clean timing can be told
  from a contaminated one.
"""
from __future__ import annotations

import os
import platform
import signal
import socket
import subprocess
import threading
import time

import psutil

MIB = 1024 * 1024
NVSMI = "nvidia-smi"


# ----------------------------------------------------------------------------- nvidia-smi
def _nvsmi(args, timeout=10):
    try:
        r = subprocess.run([NVSMI, *args], capture_output=True, text=True, timeout=timeout)
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None
    if r.returncode != 0:
        return None
    return [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def gpu_inventory() -> list[dict]:
    """All GPUs as nvidia-smi sees them (index = PCI bus order)."""
    rows = _nvsmi(["--query-gpu=index,uuid,name,memory.total,driver_version",
                   "--format=csv,noheader,nounits"])
    out = []
    for ln in rows or []:
        p = [x.strip() for x in ln.split(",")]
        if len(p) >= 5:
            out.append({"index": int(p[0]), "uuid": p[1], "name": p[2],
                        "memory_total_mib": _num(p[3]), "driver": p[4]})
    return out


def compute_apps() -> dict[int, list[tuple[float, str]]] | None:
    """pid -> [(used_mib, gpu_uuid), ...] from nvidia-smi; None if nvidia-smi is unavailable."""
    rows = _nvsmi(["--query-compute-apps=pid,used_memory,gpu_uuid", "--format=csv,noheader,nounits"])
    if rows is None:
        return None
    out: dict[int, list] = {}
    for ln in rows:
        p = [x.strip() for x in ln.split(",")]
        if len(p) < 2 or not p[0].isdigit():
            continue
        used = _num(p[1])
        if used is None:
            continue
        out.setdefault(int(p[0]), []).append((used, p[2] if len(p) > 2 else ""))
    return out


def device_used(indices) -> dict[int, float]:
    if not indices:
        return {}
    rows = _nvsmi(["--query-gpu=index,memory.used", "--format=csv,noheader,nounits",
                   "-i", ",".join(map(str, indices))])
    out = {}
    for ln in rows or []:
        p = [x.strip() for x in ln.split(",")]
        if len(p) == 2 and _num(p[1]) is not None:
            out[int(p[0])] = _num(p[1])
    return out


def gpu_busy(indices, max_used_mib=500.0) -> dict:
    """{index: [pids]} of the given GPUs that are NOT idle (any compute app, or > max_used_mib used)."""
    inv = {g["index"]: g["uuid"] for g in gpu_inventory()}
    apps = compute_apps() or {}
    used = device_used(indices)
    out = {}
    for i in indices:
        pids = [pid for pid, lst in apps.items() if any(u == inv.get(i) for _, u in lst)]
        if pids or used.get(i, 0.0) > max_used_mib:
            out[i] = pids
    return out


def runner_jobs(exclude=()) -> list:
    """Other runner jobs on this host: processes `... run.py ... --method M --setting S ...` (any user)."""
    out = []
    ex = set(exclude)
    for p in psutil.process_iter(["pid", "cmdline", "username"]):
        try:
            cl = p.info["cmdline"] or []
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        if p.info["pid"] in ex or "--method" not in cl or not any(a.endswith("run.py") for a in cl[:3]):
            continue

        def val(flag):
            return cl[cl.index(flag) + 1] if flag in cl and cl.index(flag) + 1 < len(cl) else "?"
        out.append({"pid": p.info["pid"], "user": p.info.get("username"),
                    "job": f"{val('--method')}/{val('--setting')}/seed_{val('--seed')}"})
    return out


# ----------------------------------------------------------------------------- host info
def cpu_model() -> str:
    try:
        with open("/proc/cpuinfo") as fh:
            for ln in fh:
                if ln.lower().startswith("model name"):
                    return ln.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def host_info(gpu_indices=None) -> dict:
    inv = gpu_inventory()
    sel = [g for g in inv if gpu_indices is not None and g["index"] in gpu_indices]
    return {
        "host": socket.gethostname(),
        "cpu_model": cpu_model(),
        "n_cpus_logical": psutil.cpu_count(logical=True),
        "n_cpus_physical": psutil.cpu_count(logical=False),
        "mem_total_gib": round(psutil.virtual_memory().total / 1024 ** 3, 1),
        "os": platform.platform(),
        "gpu_model": ", ".join(sorted({g["name"] for g in sel})) or None,
        "gpu_indices": [g["index"] for g in sel],
        "gpu_uuids": [g["uuid"] for g in sel],
        "gpu_memory_total_mib": [g["memory_total_mib"] for g in sel],
        "nvidia_driver": inv[0]["driver"] if inv else None,
        "host_gpus": [f'{g["index"]}:{g["name"]}' for g in inv],
    }


# ----------------------------------------------------------------------------- process tree
def _proc_key(p: psutil.Process):
    try:
        return (p.pid, p.create_time())
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return None


def _alive(p: psutil.Process) -> bool:
    try:
        return p.is_running() and p.status() != psutil.STATUS_ZOMBIE
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False


def kill_tree(procs, sig=signal.SIGTERM, grace_s=10.0) -> int:
    """Signal every process, wait ``grace_s``, SIGKILL survivors. Returns how many were signalled.

    Waits by polling, never by waitpid: the launched process must stay un-reaped so that
    run_monitored's os.wait4 gets its exit status and rusage.
    """
    alive = []
    for p in procs:
        try:
            p.send_signal(sig)
            alive.append(p)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    t_end = time.monotonic() + grace_s
    while time.monotonic() < t_end and any(_alive(p) for p in alive):
        time.sleep(0.2)
    for p in alive:
        if _alive(p):
            try:
                p.kill()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
    return len(alive)


class TreeMonitor:
    """Poll the process tree of ``root_pid`` in a background thread.

    exclude_root: do not count the root's own RSS in ``peak_rss_mib`` (the root is the
    ``conda run`` launcher, whose ~100 MiB is not the method's); it is reported in
    ``peak_rss_incl_launcher_mib``.
    """

    def __init__(self, root_pid: int, interval: float = 1.0, gpu_indices=None,
                 exclude_root: bool = False, query_gpu: bool = True, jobs_every_s: float = 5.0):
        self.root_pid = root_pid
        self.interval = interval
        self.gpu_indices = list(gpu_indices or [])
        self.exclude_root = exclude_root
        self.query_gpu = query_gpu
        self._known: dict = {}          # (pid, create_time) -> Process, every process seen in the tree
        try:
            self._root = psutil.Process(root_pid)
            self._known[_proc_key(self._root)] = self._root
        except psutil.NoSuchProcess:
            self._root = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="tree-monitor", daemon=True)
        self._lock = threading.Lock()
        self.n_samples = 0
        self.peak_rss = 0            # bytes, excluding the launcher if exclude_root
        self.peak_rss_all = 0        # bytes, whole tree
        self.peak_gpu = 0.0          # MiB, tree PIDs in compute-apps
        self.peak_gpu_device = {}    # index -> MiB used on the device (all processes)
        self.base_gpu_device = device_used(self.gpu_indices) if query_gpu else {}
        self.gpu_uuids_used: set = set()
        self.peak_nprocs = 0
        self.peak_threads = 0
        self.gpu_available = None
        self.cpu_affinity_n = None   # CPUs the launched process may run on (children inherit it)
        self.rss_timeline: list = []   # (t, rss_mib, gpu_mib), thinned to <= 1000 points
        self.errors: list = []         # sampling exceptions (never fatal), reported in runtime.json
        # contention
        self.job_uuids = ({g["uuid"] for g in gpu_inventory() if g["index"] in self.gpu_indices}
                          if (query_gpu and self.gpu_indices) else set())
        self.load = {"n": 0, "sum1": 0.0, "min1": None, "max1": None, "max5": None}
        self.load_start = os.getloadavg()
        self.cotenant = {"n_samples_any": 0, "max_procs": 0, "max_mib": 0.0, "seen": {}}
        self.jobs_every_s = jobs_every_s
        self._jobs_next = 0.0
        self.other_jobs = {"n_checks": 0, "n_checks_any": 0, "max": 0, "sum": 0, "seen": {}}
        self._exclude_jobs = {os.getpid(), os.getppid()}   # this runner and a job-list parent are not "other" jobs

    # -- tree
    def tree(self) -> list:
        """Live processes of the tree. Every process seen before is searched as a root too, so workers that
        were re-parented after their parent exited are still counted."""
        procs = {}
        roots = [self._root] if self._root is not None else []
        roots += [p for p in list(self._known.values()) if p is not self._root]
        for r in roots:
            try:
                if not r.is_running():
                    continue
                k = _proc_key(r)
                if k:
                    procs[k] = r
                for c in r.children(recursive=True):
                    k = _proc_key(c)
                    if k:
                        procs[k] = c
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
        self._known.update(procs)
        return list(procs.values())

    def sample(self, t0=None):
        procs = self.tree()
        if self.cpu_affinity_n is None and self._root is not None:
            try:
                self.cpu_affinity_n = len(self._root.cpu_affinity())
            except (psutil.NoSuchProcess, psutil.AccessDenied, AttributeError):
                pass
        rss = rss_all = 0
        nthreads = 0
        pids = set()
        for p in procs:
            try:
                m = p.memory_info().rss
                nthreads += p.num_threads()
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
            pids.add(p.pid)
            rss_all += m
            if not (self.exclude_root and p.pid == self.root_pid):
                rss += m
        gpu = 0.0
        if self.query_gpu:
            apps = compute_apps()
            self.gpu_available = bool(self.gpu_available) or apps is not None   # True once nvidia-smi answered
            for pid in pids & set(apps or {}):
                for used, uuid in apps[pid]:
                    gpu += used
                    self.gpu_uuids_used.add(uuid)
            if self.job_uuids and apps:
                co = {pid: sum(u for u, g in lst if g in self.job_uuids) for pid, lst in apps.items()
                      if pid not in pids and any(g in self.job_uuids for _, g in lst)}
                if co:
                    c = self.cotenant
                    c["n_samples_any"] += 1
                    c["max_procs"] = max(c["max_procs"], len(co))
                    c["max_mib"] = max(c["max_mib"], float(sum(co.values())))
                    for pid, mib in co.items():
                        if pid not in c["seen"] and len(c["seen"]) < 20:
                            try:
                                pr = psutil.Process(pid)
                                c["seen"][pid] = {"user": pr.username(), "name": pr.name(), "mib": mib}
                            except (psutil.NoSuchProcess, psutil.AccessDenied):
                                c["seen"][pid] = {"user": None, "name": None, "mib": mib}
            for i, u in device_used(self.gpu_indices).items():
                self.peak_gpu_device[i] = max(self.peak_gpu_device.get(i, 0.0), u)
        l1, _, l5 = os.getloadavg()
        ld = self.load
        ld["n"] += 1
        ld["sum1"] += l1
        ld["min1"] = l1 if ld["min1"] is None else min(ld["min1"], l1)
        ld["max1"] = l1 if ld["max1"] is None else max(ld["max1"], l1)
        ld["max5"] = l5 if ld["max5"] is None else max(ld["max5"], l5)
        now = time.monotonic()
        if now >= self._jobs_next:
            self._jobs_next = now + self.jobs_every_s
            others = runner_jobs(exclude=self._exclude_jobs | pids)
            oj = self.other_jobs
            oj["n_checks"] += 1
            oj["n_checks_any"] += bool(others)
            oj["max"] = max(oj["max"], len(others))
            oj["sum"] += len(others)
            for o in others:
                if o["pid"] not in oj["seen"] and len(oj["seen"]) < 20:
                    oj["seen"][o["pid"]] = o
        with self._lock:
            self.n_samples += 1
            self.peak_rss = max(self.peak_rss, rss)
            self.peak_rss_all = max(self.peak_rss_all, rss_all)
            self.peak_gpu = max(self.peak_gpu, gpu)
            self.peak_nprocs = max(self.peak_nprocs, len(pids))
            self.peak_threads = max(self.peak_threads, nthreads)
            t = round(time.monotonic() - (t0 or 0), 1)
            self.rss_timeline.append((t, round(rss / MIB, 1), gpu))
            if len(self.rss_timeline) > 1000:
                self.rss_timeline = self.rss_timeline[::2]

    def _loop(self):
        t0 = time.monotonic()
        nxt = t0
        while not self._stop.is_set():
            try:
                self.sample(t0)
            except Exception as e:  # never let monitoring kill the run
                if len(self.errors) < 10:
                    self.errors.append(repr(e))
            nxt += self.interval
            self._stop.wait(max(0.0, nxt - time.monotonic()))

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=30)

    def leftovers(self) -> list:
        """Descendants still alive after the root was reaped (daemons, orphaned workers)."""
        out = []
        for p in self._known.values():
            if p.pid == self.root_pid:
                continue
            if _alive(p):
                out.append(p)
        return out

    def summary(self) -> dict:
        with self._lock:
            return {
                "peak_rss_mib": round(self.peak_rss / MIB, 1),
                "peak_rss_incl_launcher_mib": round(self.peak_rss_all / MIB, 1),
                "peak_gpu_mib": round(self.peak_gpu, 1) if self.gpu_available else (None if self.query_gpu else 0.0),
                "peak_gpu_device_used_mib": {str(k): v for k, v in self.peak_gpu_device.items()},
                "baseline_gpu_device_used_mib": {str(k): v for k, v in self.base_gpu_device.items()},
                "gpu_uuids_used": sorted(self.gpu_uuids_used),
                "cpu_affinity_n": self.cpu_affinity_n,
                "peak_n_procs": self.peak_nprocs,
                "peak_n_threads": self.peak_threads,
                "n_samples": self.n_samples,
                "poll_interval_s": self.interval,
                "host_load": {"load1_start": round(self.load_start[0], 2), "load5_start": round(self.load_start[1], 2),
                              "load1_min": self.load["min1"], "load1_max": self.load["max1"],
                              "load1_mean": round(self.load["sum1"] / self.load["n"], 2) if self.load["n"] else None,
                              "load5_max": self.load["max5"], "n_cpus_logical": psutil.cpu_count(logical=True),
                              "n_cpus_physical": psutil.cpu_count(logical=False)},
                "contention": {
                    "other_runner_jobs_max": self.other_jobs["max"],
                    "other_runner_jobs_mean": round(self.other_jobs["sum"] / self.other_jobs["n_checks"], 2)
                    if self.other_jobs["n_checks"] else None,
                    "other_runner_jobs_fraction": round(self.other_jobs["n_checks_any"] / self.other_jobs["n_checks"], 3)
                    if self.other_jobs["n_checks"] else None,
                    "other_runner_jobs_check_every_s": self.jobs_every_s,
                    "other_runner_jobs_seen": list(self.other_jobs["seen"].values()),
                    "gpu_cotenant_checked": bool(self.job_uuids),
                    "gpu_cotenant_procs_max": self.cotenant["max_procs"] if self.job_uuids else None,
                    "gpu_cotenant_mib_max": self.cotenant["max_mib"] if self.job_uuids else None,
                    "gpu_cotenant_fraction": round(self.cotenant["n_samples_any"] / self.n_samples, 3)
                    if (self.job_uuids and self.n_samples) else None,
                    "gpu_cotenants_seen": [{"pid": k, **v} for k, v in self.cotenant["seen"].items()],
                },
                "monitor_errors": list(self.errors),
            }


def run_monitored(cmd, env=None, cwd=None, log_fh=None, interval=1.0, gpu_indices=None,
                  exclude_root=False, timeout_s=None, query_gpu=True, preexec_fn=None) -> dict:
    """Launch ``cmd``, monitor it until it exits, return exit code + timing + peaks.

    stdout and stderr of the child go to ``log_fh`` (combined). Ctrl-C / SIGTERM to the runner
    kill the whole tree and are reported as status 'interrupted'.
    """
    start_wall = time.time()
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, env=env, cwd=cwd, stdout=log_fh, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, start_new_session=True, preexec_fn=preexec_fn)
    mon = TreeMonitor(proc.pid, interval=interval, gpu_indices=gpu_indices,
                      exclude_root=exclude_root, query_gpu=query_gpu).start()
    state = {"timed_out": False, "interrupted": False}

    def _kill(reason):
        state[reason] = True
        kill_tree(mon.tree())

    timer = None
    if timeout_s:
        timer = threading.Timer(timeout_s, _kill, args=("timed_out",))
        timer.daemon = True
        timer.start()
    old_term = signal.getsignal(signal.SIGTERM)

    def _on_term(signum, frame):
        raise KeyboardInterrupt
    try:
        signal.signal(signal.SIGTERM, _on_term)
    except ValueError:  # not in the main thread
        old_term = None
    status = rusage = None
    try:
        while True:
            try:
                _, status, rusage = os.wait4(proc.pid, 0)
                break
            except KeyboardInterrupt:   # kill the tree, then keep waiting to reap the exit status and rusage
                _kill("interrupted")
            except ChildProcessError:  # reaped elsewhere (should not happen): status unknown
                break
    finally:
        end_t = time.monotonic()
        end_wall = time.time()
        if timer:
            timer.cancel()
        if old_term is not None:
            signal.signal(signal.SIGTERM, old_term)
    code = os.waitstatus_to_exitcode(status) if status is not None else -signal.SIGTERM
    proc.returncode = code
    left = mon.leftovers()
    n_left = kill_tree(left, grace_s=5) if left else 0
    mon.stop()
    res = mon.summary()
    # the tree peak is at least the kernel's exact peak of its largest single process; this floor
    # matters for runs shorter than a few poll intervals (sampling can miss their peak)
    kmax = round(rusage.ru_maxrss / 1024, 1) if rusage else None
    res["peak_rss_sampled_mib"] = res["peak_rss_mib"]
    if kmax is not None and kmax > res["peak_rss_mib"]:
        res["peak_rss_mib"] = kmax
    res.update({
        "exit_code": code,
        "start": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(start_wall)),
        "end": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(end_wall)),
        "start_epoch": round(start_wall, 3),
        "end_epoch": round(end_wall, 3),
        "wall_s": round(end_t - t0, 2),
        "max_single_proc_rss_mib_kernel": kmax,  # ru_maxrss is KiB on Linux
        "cpu_user_s": round(rusage.ru_utime, 2) if rusage else None,
        "cpu_sys_s": round(rusage.ru_stime, 2) if rusage else None,
        "timed_out": state["timed_out"],
        "interrupted": state["interrupted"],
        "leftover_procs_killed": n_left,
        "timeline": mon.rss_timeline,
    })
    return res
