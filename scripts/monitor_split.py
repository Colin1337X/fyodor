"""Sample one Windows benchmark process, physical RAM and device-wide NVIDIA metrics.

python -B scripts/monitor_split.py --pid 1234 --out samples.jsonl --interval 15
python -B scripts/monitor_split.py --summary samples.jsonl

CPU time, page faults (including soft faults) and I/O are cumulative process
counters. I/O includes cached and non-disk transfers. GPU data covers all
workloads on each device. Missing observations are excluded from summaries.
"""
import argparse
import csv
import ctypes as c
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time


U32, U64 = c.c_uint32, c.c_uint64


class MemoryStatus(c.Structure):  # MEMORYSTATUSEX
    _fields_ = [("length", U32), ("load", U32), ("total", U64), ("available", U64),
                ("other", U64 * 5)]


class ProcessMemory(c.Structure):  # PROCESS_MEMORY_COUNTERS_EX
    _fields_ = [("cb", U32), ("faults", U32), ("peak", c.c_size_t), ("working", c.c_size_t),
                ("quota", c.c_size_t * 4), ("pagefile", c.c_size_t), ("peak_pagefile", c.c_size_t),
                ("private", c.c_size_t)]


class ProcessIO(c.Structure):  # IO_COUNTERS
    _fields_ = [(name, U64) for name in ("reads", "writes", "other", "read_bytes", "write_bytes", "other_bytes")]


class Process:
    def __init__(self, pid):
        self.kernel = k = c.WinDLL("kernel32", use_last_error=True)
        self.psapi = c.WinDLL("psapi", use_last_error=True)
        handle, ptr = c.c_void_p, c.POINTER
        k.OpenProcess.argtypes = [U32, c.c_int, U32]
        k.OpenProcess.restype = handle
        k.CloseHandle.argtypes = [handle]
        k.WaitForSingleObject.argtypes = [handle, U32]
        k.WaitForSingleObject.restype = U32
        k.GetExitCodeProcess.argtypes = [handle, ptr(U32)]
        k.GetProcessTimes.argtypes = [handle] + [ptr(U64)] * 4
        k.GetProcessIoCounters.argtypes = [handle, ptr(ProcessIO)]
        k.GlobalMemoryStatusEx.argtypes = [ptr(MemoryStatus)]
        self.psapi.GetProcessMemoryInfo.argtypes = [handle, ptr(ProcessMemory), U32]
        # SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION. Keep a single
        # read-only handle so a recycled PID can never change the target.
        self.handle = k.OpenProcess(0x100000 | 0x1000, False, pid)
        if not self.handle:
            raise c.WinError(c.get_last_error())

    def exited(self, millis):
        status = self.kernel.WaitForSingleObject(self.handle, millis)
        if status not in (0, 258):  # WAIT_OBJECT_0, WAIT_TIMEOUT
            raise c.WinError(c.get_last_error())
        return status == 0

    def sample(self, exited):
        k, h = self.kernel, self.handle
        created, ended, kernel, user = U64(), U64(), U64(), U64()
        cpu = k.GetProcessTimes(h, created, ended, kernel, user)
        io = ProcessIO()
        counts = k.GetProcessIoCounters(h, io)
        memory = ProcessMemory(c.sizeof(ProcessMemory))
        process = self.psapi.GetProcessMemoryInfo(h, memory, memory.cb)
        row = dict(cpu_s=(kernel.value + user.value) / 1e7 if cpu else None,
                   user_s=user.value / 1e7 if cpu else None, kernel_s=kernel.value / 1e7 if cpu else None,
                   peak_working_set_bytes=memory.peak if process else None,
                   peak_private_commit_bytes=memory.peak_pagefile if process else None,
                   page_faults=memory.faults if process else None,
                   io_read_bytes=io.read_bytes if counts else None, io_write_bytes=io.write_bytes if counts else None,
                   io_read_ops=io.reads if counts else None, io_write_ops=io.writes if counts else None)
        if exited:
            # Lifetime counters and peaks can still be available on this
            # handle. Current allocations may already have been released.
            code = U32()
            row["exit_code"] = code.value if k.GetExitCodeProcess(h, code) else None
            return row
        ram = MemoryStatus(c.sizeof(MemoryStatus))
        system = k.GlobalMemoryStatusEx(ram)
        row.update(ram_total_bytes=ram.total if system else None,
                   ram_available_bytes=ram.available if system else None,
                   working_set_bytes=memory.working if process else None,
                   private_commit_bytes=memory.private if process else None)
        return row

    def close(self):
        self.kernel.CloseHandle(self.handle)


GPU = {"index": "index", "pci_bus_id": "pci.bus_id", "total_mib": "memory.total",
       "free_mib": "memory.free", "used_mib": "memory.used", "gpu_pct": "utilization.gpu",
       "memory_pct": "utilization.memory", "sm_mhz": "clocks.sm", "memory_mhz": "clocks.mem",
       "power_w": "power.draw", "power_limit_w": "power.limit", "temperature_c": "temperature.gpu",
       "pcie_gen": "pcie.link.gen.current", "pcie_width": "pcie.link.width.current"}


def number(value):
    try:
        x = float(value)
        if math.isfinite(x):
            return int(x) if x.is_integer() else x
    except ValueError:
        pass
    return None


def gpu_sample(smi):
    if not smi:
        return [], "unavailable"
    try:
        data = subprocess.check_output([smi, "--query-gpu=" + ",".join(GPU.values()),
                                        "--format=csv,noheader,nounits"], timeout=4,
                                       stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
    except (OSError, subprocess.SubprocessError):
        return [], "query_failed"
    devices = []
    for values in csv.reader(data.decode(errors="replace").splitlines(), skipinitialspace=True):
        if len(values) == len(GPU):
            devices.append({key: value if key == "pci_bus_id" else number(value)
                            for key, value in zip(GPU, values)})
    return devices, "ok" if devices else "no_data"


def watch(pid, out, interval):
    smi = shutil.which("nvidia-smi")
    target = Process(pid)
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("x", encoding="utf-8") as stream:
            start = time.monotonic()
            exited = target.exited(0)
            while True:
                now = time.monotonic()
                row = dict(pid=pid, event="exit" if exited else "sample", elapsed_s=round(now - start, 6),
                           utc=datetime.now(timezone.utc).isoformat(timespec="milliseconds"))
                row.update(target.sample(exited))
                if not exited:
                    row["gpus"], row["gpu_status"] = gpu_sample(smi)
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)
                if exited:
                    break
                wait = max(0, now + interval - time.monotonic())
                exited = target.exited(math.ceil(wait * 1000))
    finally:
        target.close()


def stats(rows, key):
    values = [row[key] for row in rows if row.get(key) is not None]
    if not values:
        return None
    return dict(samples=len(values), min=min(values), max=max(values), mean=round(sum(values) / len(values), 3))


def summary(path):
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if not line.endswith("\n"):
                    break  # A partial final record while the monitor is active.
                raise
            if row["event"] not in ("sample", "exit") or (rows and
                    (rows[0]["pid"] != row["pid"] or row["elapsed_s"] < rows[-1]["elapsed_s"]
                     or rows[-1]["event"] == "exit")):
                raise ValueError("Expected one chronological process trace")
            rows.append(row)
    if not rows:
        raise ValueError("No complete records")
    first, last = rows[0], rows[-1]
    samples = [row for row in rows if row["event"] == "sample"]
    result = dict(pid=first["pid"], samples=len(samples), start_utc=first["utc"], end_utc=last["utc"],
                  elapsed_s=round(last["elapsed_s"] - first["elapsed_s"], 6), exited=last["event"] == "exit",
                  exit_code=last.get("exit_code"), gpu_missing_samples=sum(not r.get("gpus") for r in samples))
    counters = ("cpu_s", "user_s", "kernel_s", "io_read_bytes", "io_write_bytes", "io_read_ops",
                "io_write_ops", "page_faults")
    result["counters"] = {}
    for key in counters:
        values = [row[key] for row in rows if row.get(key) is not None]
        delta = values[-1] - values[0] if len(values) > 1 else None
        if key == "page_faults" and delta is not None:
            delta %= 2**32
        result["counters"][key] = dict(samples=len(values), last=values[-1] if values else None, delta=delta)
    result["memory"] = {key: stats(rows, key) for key in ("ram_total_bytes", "ram_available_bytes",
                        "working_set_bytes", "peak_working_set_bytes", "private_commit_bytes",
                        "peak_private_commit_bytes")}
    devices = {}
    for sample in samples:
        for gpu in sample.get("gpus") or []:
            devices.setdefault(gpu["pci_bus_id"], []).append(gpu)
    result["gpus"] = {bus: {key: stats(records, key) for key in GPU if key not in ("index", "pci_bus_id")}
                      for bus, records in devices.items()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pid", type=int, help="Process to observe until exit")
    mode.add_argument("--summary", type=Path, help="Read an existing trace and print JSON")
    parser.add_argument("--out", type=Path, help="New JSONL trace file")
    parser.add_argument("--interval", type=int, choices=range(10, 21), default=15, metavar="10..20",
                        help="Seconds per sample (default 15)")
    args = parser.parse_args()
    try:
        if args.summary:
            if args.out:
                parser.error("--summary writes to stdout")
            print(json.dumps(summary(args.summary), indent=2, allow_nan=False))
        elif os.name != "nt" or not args.out or not 0 < args.pid < 2**32:
            parser.error("Capture requires Windows, a valid --pid and --out")
        else:
            watch(args.pid, args.out, args.interval)
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
