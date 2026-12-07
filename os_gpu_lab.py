#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OS Lab - Concurrent vs Parallel AI Workloads on One GPU
=======================================================
Topik OS  : Concurrency (thread, process, semaphore, lock, queue, scheduling)
            didukung Memory Management (VRAM, caching allocator).
Framework : PyTorch  | Model: ResNet18 (dari awal) | Data: Rice Image Dataset (5 kelas)

Cara pakai (Google Colab, runtime GPU):
    python os_gpu_lab.py --data /path/ke/Rice_Image_Dataset          # eksperimen lengkap
    python os_gpu_lab.py --data /path/ke/Rice_Image_Dataset --quick  # versi cepat
    python os_gpu_lab.py --synthetic --device cpu --quick            # uji tanpa GPU/dataset

Peta konsep OS -> kode (dipakai di laporan):
    CPU scheduler / prioritas ..... queue.PriorityQueue, urutan dispatch, prioritas CUDA stream
    Thread (concurrent) ........... strat_threading       : 1 proses, banyak thread, 1 CUDA context
    Process (parallel) ............ strat_multiprocessing : banyak proses, tiap proses 1 CUDA context
    Semaphore (admission control).. sem membatasi berapa task boleh memegang VRAM bersamaan
    Mutex / Lock .................. EventLog (file log bersama), results_lock
    IPC / message queue ........... mp.Queue (task dan hasil antar proses)
    Memory manager / VRAM ......... caching allocator PyTorch, empty_cache, AMP, batch size
    I/O ........................... load_shard (baca file + decode), decode cache di disk
    Failure handling .............. execute_task: retry batch/2 -> fallback CPU -> error flag
"""
import argparse
import contextlib
import gc
import json
import math
import os
import queue
import random
import shutil
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F
from PIL import Image

try:
    import psutil
except ImportError:  # psutil opsional
    psutil = None

CLASSES = ["Arborio", "Basmati", "Ipsala", "Jasmine", "Karacadag"]
IMG = 128
MIB = 1024 * 1024


class InvalidDataError(Exception):
    """Input rusak / hasil tidak valid (bukan salah memori)."""


# =====================================================================
# Konfigurasi
# =====================================================================
@dataclass
class Cfg:
    strategy: str = "sequential"   # sequential | threading | multiprocessing
    label: str = "run"
    workers: int = 3               # jumlah thread atau proses
    gpu_slots: int = 2             # nilai semaphore: task yang boleh memegang VRAM bersamaan
    bs: int = 64                   # batch size
    epochs: int = 2                # epoch untuk task train
    amp: bool = False              # mixed precision (fp16)
    release: bool = False          # empty_cache() setelah tiap task
    use_cache: bool = False        # decode cache di disk (hindari decode ulang)
    dedup: bool = False            # lewati task inference duplikat
    inject: bool = False           # sisipkan task gagal (OOM dan data rusak)
    oom_bs: int = 4096             # batch size sengaja terlalu besar untuk task OOM
    max_retries: int = 4           # berapa kali batch dibagi dua sebelum fallback CPU
    max_bad_ratio: float = 0.5     # batas file rusak yang masih ditoleransi
    images_per_task: int = 1200
    device: str = "auto"           # auto | cuda | cpu
    out_dir: str = "lab_out"
    cache_dir: str = "lab_out/cache"
    seed: int = 0


# =====================================================================
# Data (I/O stage)
# =====================================================================
def find_root(path):
    for dirpath, dirnames, _ in os.walk(path):
        if CLASSES[0] in dirnames:
            return dirpath
    raise FileNotFoundError(f"Folder kelas {CLASSES[0]} tidak ditemukan di {path}")


def list_images(root, n, seed):
    items = []
    for ci, c in enumerate(CLASSES):
        items += [(str(p), ci) for p in sorted(Path(root, c).glob("*.jpg"))]
    random.Random(seed).shuffle(items)
    return items[:n]


def make_synthetic(root, n_per_class, seed=0):
    rng = np.random.default_rng(seed)
    for c in CLASSES:
        d = Path(root, c)
        d.mkdir(parents=True, exist_ok=True)
        for i in range(n_per_class):
            arr = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
            Image.fromarray(arr).save(d / f"{c}_{i}.jpg", quality=80)
    return str(root)


def decode(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB").resize((IMG, IMG)), dtype=np.uint8)


def load_shard(files, shard_key, cfg):
    """Baca + decode satu shard. File rusak dilewati; terlalu banyak rusak -> InvalidDataError."""
    cpath = Path(cfg.cache_dir, f"{shard_key}_{IMG}.npz") if cfg.use_cache else None
    if cpath is not None and cpath.exists():
        d = np.load(cpath)
        return d["x"], d["y"], 0
    xs, ys, skipped = [], [], 0
    for p, label in files:
        try:
            xs.append(decode(p))
            ys.append(label)
        except Exception:
            skipped += 1
    if not xs or skipped / len(files) > cfg.max_bad_ratio:
        raise InvalidDataError(f"{skipped}/{len(files)} file tidak terbaca")
    x, y = np.stack(xs), np.array(ys, dtype=np.int64)
    if cpath is not None:
        cpath.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(f"{cpath}.{os.getpid()}.{threading.get_ident()}.tmp.npz")
        np.savez(str(tmp), x=x, y=y)
        os.replace(tmp, cpath)  # atomic: pembaca lain tidak melihat file setengah jadi
    return x, y, skipped


# =====================================================================
# Workload
# =====================================================================
def build_tasks(cfg, items):
    n = cfg.images_per_task
    shards = [items[i * n:(i + 1) * n] for i in range(5)]

    def T(name, kind, prio, k, **kw):
        d = dict(name=name, kind=kind, priority=prio, shard=f"shard{k}",
                 files=shards[k], bs=cfg.bs)
        d.update(kw)
        return d

    tasks = [
        T("infer-A", "infer", 0, 0),        # prioritas tinggi (mis. permintaan interaktif)
        T("infer-A-dup", "infer", 0, 0),    # permintaan duplikat -> komputasi redundan
        T("train-1", "train", 1, 1),
        T("train-2", "train", 1, 2),
        T("infer-B", "infer", 1, 1),
        T("train-3", "train", 2, 3),        # prioritas rendah (batch job)
        T("train-4", "train", 2, 4),
    ]
    if cfg.inject:
        tasks.append(T("oom-large-batch", "train", 1, 0, bs=cfg.oom_bs,
                       tile_to_batch=True, oom_probe=True))
        bad = Path(cfg.out_dir, "corrupt")
        tasks.append(T("corrupt-input", "train", 1, 0, shard="corrupt",
                       files=[(str(bad / f"bad_{i}.jpg"), 0) for i in range(32)]))
    return tasks


def dedup_tasks(tasks):
    seen, keep, skipped = {}, [], []
    for t in tasks:
        key = (t["kind"], t["shard"], t["bs"])
        if t["kind"] == "infer" and key in seen:
            skipped.append(dict(name=t["name"], kind=t["kind"], priority=t["priority"],
                                status="skipped_duplicate", duplicate_of=seen[key],
                                t_data_s=0.0, t_wait_s=0.0, t_gpu_s=0.0))
        else:
            keep.append(t)
            if t["kind"] == "infer":
                seen[key] = t["name"]
    return keep, skipped


# =====================================================================
# Sinkronisasi: lock untuk resource bersama (file log)
# =====================================================================
class EventLog:
    def __init__(self, path, lock):
        self.path, self.lock = path, lock

    def write(self, msg):
        with self.lock:  # mutual exclusion: dua penulis tidak boleh saling menimpa
            with open(self.path, "a") as f:
                f.write(f"{time.monotonic():.3f} pid={os.getpid()} "
                        f"{threading.current_thread().name} {msg}\n")


# =====================================================================
# GPU stage + memory management
# =====================================================================
def pick_device(cfg):
    if cfg.device == "cpu" or not torch.cuda.is_available():
        return "cpu"
    return "cuda"


def is_oom(e):
    return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()


def cleanup(device):
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()  # kembalikan blok cache yang menganggur ke driver


def warm_up(device):
    """Inisialisasi CUDA context + cuDNN sebelum waktu diukur (biaya ini dicatat terpisah)."""
    if device == "cuda":
        a = torch.randn(8, 3, 32, 32, device="cuda")
        w = torch.randn(4, 3, 3, 3, device="cuda")
        F.conv2d(a, w).sum().item()
        torch.cuda.synchronize()
        del a, w
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def mem_stats(device):
    if device != "cuda":
        return dict(peak_alloc_mib=None, peak_reserved_mib=None)
    return dict(peak_alloc_mib=torch.cuda.max_memory_allocated() / MIB,
                peak_reserved_mib=torch.cuda.max_memory_reserved() / MIB)


def gpu_stage(task, x, y, bs, cfg, dev):
    import torchvision
    train = task["kind"] == "train"
    if dev == "cpu" and task.get("oom_probe") and bs > 4 * cfg.bs:
        raise torch.cuda.OutOfMemoryError("simulated OOM (mode CPU)")
    model = torchvision.models.resnet18(weights=None, num_classes=len(CLASSES)).to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    amp = cfg.amp and dev == "cuda"
    # prioritas CUDA stream: -1 = tinggi. Scheduler GPU lebih dulu melayani stream prioritas tinggi.
    stream = torch.cuda.Stream(priority=-1 if task["priority"] == 0 else 0) if dev == "cuda" else None
    rng = np.random.default_rng(cfg.seed)
    loss_val, images = torch.zeros(()), 0
    with (torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext()):
        if train:
            model.train()
            opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
            scaler = torch.amp.GradScaler(dev, enabled=amp)
        else:
            model.eval()
        n = len(x)
        for _ in range(cfg.epochs if train else 1):
            order = rng.permutation(n)
            for i in range(0, n, bs):
                idx = order[i:i + bs]
                if len(idx) < 2:  # BatchNorm butuh >1 sampel
                    continue
                xb = torch.from_numpy(x[idx]).to(dev).permute(0, 3, 1, 2).float().div_(255)
                xb = (xb - mean) / std
                yb = torch.from_numpy(y[idx]).to(dev)
                if train:
                    opt.zero_grad(set_to_none=True)  # bebaskan memori gradien, bukan hanya nol-kan
                    with torch.autocast(dev, dtype=torch.float16, enabled=amp):
                        loss = F.cross_entropy(model(xb), yb)
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                else:
                    with torch.inference_mode(), torch.autocast(dev, dtype=torch.float16, enabled=amp):
                        loss = F.cross_entropy(model(xb).float(), yb)
                loss_val = loss.detach()
                images += len(idx)
        if dev == "cuda":
            torch.cuda.current_stream().synchronize()
        lv = float(loss_val)
    if not math.isfinite(lv):
        raise InvalidDataError("loss tidak finite (NaN/Inf)")
    return lv, images


def execute_task(task, cfg, device, sem, evlog):
    """Satu task lengkap: I/O -> (admission control) -> GPU -> pemulihan kegagalan."""
    rec = dict(name=task["name"], kind=task["kind"], priority=task["priority"],
               status="ok", error=None, device=device, pid=os.getpid(),
               thread=threading.current_thread().name, start_abs=time.monotonic())

    def fail(status, e):
        rec.update(status=status, error=f"{type(e).__name__}: {e}", finish_abs=time.monotonic())
        evlog.write(f"{task['name']} GAGAL status={status} error={rec['error']}")
        return rec

    # ---- 1. I/O stage (di luar semaphore, jadi bisa tumpang tindih dengan GPU task lain)
    try:
        t = time.perf_counter()
        x, y, skipped = load_shard(task["files"], task["shard"], cfg)
        if task.get("tile_to_batch"):
            x = np.tile(x, (math.ceil(task["bs"] / len(x)), 1, 1, 1))[:task["bs"]]
            y = np.tile(y, math.ceil(task["bs"] / len(y)))[:task["bs"]]
        rec.update(t_data_s=time.perf_counter() - t, skipped=skipped)
    except InvalidDataError as e:
        return fail("failed_invalid_data", e)      # input rusak: tidak ada fallback, beri flag
    except Exception as e:
        return fail("failed", e)

    # ---- 2. GPU stage dengan pemulihan OOM
    bs = task["bs"]
    for attempt in range(cfg.max_retries + 1):
        try:
            t = time.perf_counter()
            with sem:  # admission control: blok sampai ada slot VRAM
                rec["t_wait_s"] = time.perf_counter() - t
                evlog.write(f"{task['name']} mulai di GPU bs={bs} attempt={attempt}")
                t = time.perf_counter()
                loss, images = gpu_stage(task, x, y, bs, cfg, device)
                rec.update(t_gpu_s=time.perf_counter() - t, loss=loss, images=images, bs_used=bs)
            rec["status"] = "ok" if attempt == 0 else "recovered_oom"
            break
        except InvalidDataError as e:
            cleanup(device)
            return fail("failed_invalid_data", e)
        except Exception as e:
            cleanup(device)
            if is_oom(e):
                evlog.write(f"{task['name']} OOM pada bs={bs} -> coba bs={max(1, bs // 2)}")
                bs = max(1, bs // 2)
                continue
            return fail("failed", e)
    else:
        # semua percobaan OOM -> fallback path: CPU, beban dikurangi
        try:
            t = time.perf_counter()
            loss, images = gpu_stage(task, x[:256], y[:256], min(bs, 32), cfg, "cpu")
            rec.update(t_wait_s=0.0, t_gpu_s=time.perf_counter() - t, loss=loss,
                       images=images, bs_used=min(bs, 32), device="cpu", status="fallback_cpu")
        except Exception as e:
            return fail("failed", e)

    del x, y
    if cfg.release:
        cleanup(device)
    else:
        gc.collect()
    if device == "cuda":
        rec["reserved_after_mib"] = torch.cuda.memory_reserved() / MIB
    rec["finish_abs"] = time.monotonic()
    evlog.write(f"{task['name']} selesai status={rec['status']}")
    return rec


# =====================================================================
# Tiga strategi eksekusi
# =====================================================================
def strat_sequential(tasks, cfg, device, log_path):
    t_s = time.perf_counter()
    warm_up(device)
    startup = time.perf_counter() - t_s
    sem = threading.BoundedSemaphore(1)
    evlog = EventLog(log_path, threading.Lock())
    t0, recs = time.monotonic(), []
    for t in sorted(tasks, key=lambda d: d["priority"]):  # stabil: urutan prioritas, lalu submit
        recs.append(execute_task(t, cfg, device, sem, evlog))
    return dict(records=recs, t0=t0, t_end=time.monotonic(), startup_s=startup, **mem_stats(device))


def strat_threading(tasks, cfg, device, log_path):
    """Concurrency: banyak thread dalam SATU proses berbagi satu GPU dan satu CUDA context."""
    t_s = time.perf_counter()
    warm_up(device)
    startup = time.perf_counter() - t_s
    pq = queue.PriorityQueue()                       # scheduler prioritas: nomor kecil dilayani dulu
    for i, t in enumerate(tasks):
        pq.put((t["priority"], i, t))
    sem = threading.BoundedSemaphore(cfg.gpu_slots)  # batasi task yang memegang VRAM
    results_lock, recs = threading.Lock(), []
    evlog = EventLog(log_path, threading.Lock())

    def worker():
        while True:
            try:
                _, _, task = pq.get_nowait()
            except queue.Empty:
                return
            rec = execute_task(task, cfg, device, sem, evlog)
            with results_lock:                       # list hasil adalah shared state
                recs.append(rec)

    t0 = time.monotonic()
    ths = [threading.Thread(target=worker, name=f"worker-{i}") for i in range(cfg.workers)]
    for th in ths:
        th.start()
    for th in ths:
        th.join()
    return dict(records=recs, t0=t0, t_end=time.monotonic(), startup_s=startup, **mem_stats(device))


def _mp_worker(wid, task_q, res_q, sem, lock, ready, cfg_dict, device, log_path):
    cfg = Cfg(**cfg_dict)
    warm_up(device)                                  # tiap proses membuat CUDA context sendiri
    evlog = EventLog(log_path, lock)
    ready.wait()
    while True:
        task = task_q.get()
        if task is None:
            break
        res_q.put(execute_task(task, cfg, device, sem, evlog))
    res_q.put({"_summary": dict(pid=os.getpid(), **mem_stats(device))})


def strat_multiprocessing(tasks, cfg, device, log_path):
    """Parallelism: banyak PROSES, masing-masing punya interpreter, memori, dan CUDA context sendiri."""
    ctx = mp.get_context("spawn")
    task_q, res_q = ctx.Queue(), ctx.Queue()         # IPC
    sem, lock = ctx.BoundedSemaphore(cfg.gpu_slots), ctx.Lock()
    ready = ctx.Barrier(cfg.workers + 1)
    for t in sorted(tasks, key=lambda d: d["priority"]):  # prioritas lewat urutan dispatch
        task_q.put(t)
    for _ in range(cfg.workers):
        task_q.put(None)
    t_s = time.perf_counter()
    procs = [ctx.Process(target=_mp_worker,
                         args=(i, task_q, res_q, sem, lock, ready, asdict(cfg), device, log_path))
             for i in range(cfg.workers)]
    for p in procs:
        p.start()
    ready.wait(timeout=600)
    startup = time.perf_counter() - t_s              # biaya spawn + import torch + init CUDA
    t0 = time.monotonic()
    recs, summaries, t_last = [], [], t0
    deadline = time.monotonic() + 3600
    while len(recs) < len(tasks) or len(summaries) < cfg.workers:
        try:
            msg = res_q.get(timeout=5)
        except queue.Empty:
            if not any(p.is_alive() for p in procs) or time.monotonic() > deadline:
                break
            continue
        if "_summary" in msg:
            summaries.append(msg["_summary"])
        else:
            recs.append(msg)
            t_last = time.monotonic()
    for p in procs:
        p.join(timeout=30)
    pa = [s["peak_alloc_mib"] for s in summaries if s["peak_alloc_mib"] is not None]
    pr = [s["peak_reserved_mib"] for s in summaries if s["peak_reserved_mib"] is not None]
    return dict(records=recs, t0=t0, t_end=t_last, startup_s=startup,
                peak_alloc_mib=sum(pa) if pa else None,
                peak_reserved_mib=sum(pr) if pr else None,
                peak_alloc_mib_max=max(pa) if pa else None)


STRATEGIES = {"sequential": strat_sequential, "threading": strat_threading,
              "multiprocessing": strat_multiprocessing}


# =====================================================================
# Child process: menjalankan SATU eksperimen (CUDA context bersih tiap eksperimen)
# =====================================================================
def child_main(cfg):
    device = pick_device(cfg)
    items = json.load(open(Path(cfg.out_dir, "items.json")))
    tasks = build_tasks(cfg, items)
    skipped = []
    if cfg.dedup:
        tasks, skipped = dedup_tasks(tasks)
    Path(cfg.cache_dir).mkdir(parents=True, exist_ok=True)
    log_path = str(Path(cfg.out_dir, f"{cfg.label}.events.log"))
    Path(log_path).write_text("")
    res = STRATEGIES[cfg.strategy](tasks, cfg, device, log_path)
    recs = res.pop("records") + skipped
    t0 = res.pop("t0")
    t_end = res.pop("t_end")
    for r in recs:
        if "finish_abs" in r:
            r["latency_s"] = r["finish_abs"] - t0
        r.pop("finish_abs", None)
        r.pop("start_abs", None)
    done = [r for r in recs if r["status"] in ("ok", "recovered_oom", "fallback_cpu")]
    hi = [r["latency_s"] for r in done if r["priority"] == 0]
    ra = [r["reserved_after_mib"] for r in done if "reserved_after_mib" in r]
    out = dict(label=cfg.label, strategy=cfg.strategy, device=device, cfg=asdict(cfg),
               makespan_s=t_end - t0, records=recs,
               latency_high_s=statistics.mean(hi) if hi else None,
               latency_all_s=statistics.mean(r["latency_s"] for r in done) if done else None,
               reserved_after_mean_mib=statistics.mean(ra) if ra else None,
               n_ok=sum(r["status"] == "ok" for r in recs),
               n_recovered=sum(r["status"] in ("recovered_oom", "fallback_cpu") for r in recs),
               n_failed=sum(r["status"].startswith("failed") for r in recs),
               n_skipped=sum(r["status"] == "skipped_duplicate" for r in recs), **res)
    Path(cfg.out_dir, f"{cfg.label}.json").write_text(json.dumps(out, indent=1))


# =====================================================================
# Orchestrator: monitor sistem dari luar + semua eksperimen + laporan
# =====================================================================
class SysMonitor(threading.Thread):
    """Sampel nvidia-smi (VRAM total, termasuk CUDA context semua proses) dan CPU."""

    def __init__(self, interval=0.2):
        super().__init__(daemon=True)
        self.interval, self.stop_evt = interval, threading.Event()
        self.mem, self.util, self.cpu = [], [], []
        if psutil:
            psutil.cpu_percent(None)

    def run(self):
        while not self.stop_evt.is_set():
            try:
                o = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu",
                     "--format=csv,noheader,nounits"], text=True, timeout=3)
                m, u = [float(v) for v in o.strip().splitlines()[0].split(",")]
                self.mem.append(m)
                self.util.append(u)
            except Exception:
                pass
            if psutil:
                self.cpu.append(psutil.cpu_percent(None))
            self.stop_evt.wait(self.interval)

    def stop(self):
        self.stop_evt.set()
        self.join(timeout=5)

    def summary(self):
        if not self.mem:
            return dict(smi_base_mib=None, smi_peak_mib=None, smi_peak_delta_mib=None,
                        smi_mean_delta_mib=None, gpu_util_mean=None,
                        cpu_mean=statistics.mean(self.cpu) if self.cpu else None)
        base = self.mem[0]
        return dict(smi_base_mib=base, smi_peak_mib=max(self.mem),
                    smi_peak_delta_mib=max(self.mem) - base,
                    smi_mean_delta_mib=statistics.mean(self.mem) - base,
                    gpu_util_mean=statistics.mean(self.util),
                    cpu_mean=statistics.mean(self.cpu) if self.cpu else None)


def run_child(cfg):
    out = Path(cfg.out_dir, f"{cfg.label}.json")
    out.unlink(missing_ok=True)
    mon = SysMonitor()
    mon.start()
    time.sleep(0.6)  # ambil baseline VRAM sebelum child mulai
    p = subprocess.run([sys.executable, os.path.abspath(__file__), "--child", json.dumps(asdict(cfg))],
                       capture_output=True, text=True)
    mon.stop()
    if p.returncode != 0 or not out.exists():
        print(p.stdout[-2000:], p.stderr[-4000:])
        raise RuntimeError(f"Eksperimen {cfg.label} gagal")
    res = json.loads(out.read_text())
    res.update(mon.summary())
    print(f"  [{cfg.label}] makespan={res['makespan_s']:.1f}s  startup={res['startup_s']:.1f}s  "
          f"ok={res['n_ok']} recovered={res['n_recovered']} failed={res['n_failed']}", flush=True)
    return res


def avg(vals):
    vals = [v for v in vals if v is not None]
    return statistics.mean(vals) if vals else None


def fmt(v, d=1):
    return "-" if v is None else f"{v:.{d}f}"


def md_table(headers, rows):
    s = "| " + " | ".join(headers) + " |\n|" + "|".join("---" for _ in headers) + "|\n"
    return s + "\n".join("| " + " | ".join(str(c) for c in r) + " |" for r in rows) + "\n"


def env_info():
    info = dict(torch=torch.__version__, cuda=torch.version.cuda, cpu_count=os.cpu_count(),
                ram_gb=round(psutil.virtual_memory().total / 1e9, 1) if psutil else None)
    try:
        o = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                     "--format=csv,noheader"], text=True, timeout=5)
        info["gpu"] = o.strip().splitlines()[0]
    except Exception:
        info["gpu"] = "tidak ada (mode CPU)"
    return info


def orchestrate(a):
    out = Path(a.out)
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    cache = out / "cache"
    n_img, epochs, repeats = (300, 1, 1) if a.quick else (a.images, a.epochs, a.repeats)

    # --- data
    root = a.data
    if a.synthetic:
        root = make_synthetic(out / "synthetic", math.ceil(5 * n_img / 5) + 5)
    root = find_root(root)
    items = list_images(root, 5 * n_img, 0)
    assert len(items) >= 5 * n_img, "Data kurang dari 5 shard"
    Path(out, "items.json").write_text(json.dumps(items))
    bad = out / "corrupt"
    bad.mkdir()
    for i in range(32):
        (bad / f"bad_{i}.jpg").write_bytes(b"\xff\xd8\xff\xe0 bukan jpeg valid")
    print("Memanaskan cache disk OS (page cache) ...", flush=True)
    for p, _ in items:
        with open(p, "rb") as f:
            f.read()

    env = env_info()
    print("Lingkungan:", env, flush=True)
    common = dict(epochs=epochs, images_per_task=n_img, device=a.device,
                  out_dir=str(out), cache_dir=str(cache), gpu_slots=a.slots, oom_bs=a.oom_bs)
    workers = dict(sequential=1, threading=a.threads, multiprocessing=a.procs)

    def mk(label, strategy, **over):
        return Cfg(strategy=strategy, label=label, workers=workers[strategy], **{**common, **over})

    results = []

    def go(stage, label, strategy, variant="", rep=0, **over):
        r = run_child(mk(label, strategy, **over))
        r.update(stage=stage, variant=variant, rep=rep)
        results.append(r)
        return r

    stages = a.stages.upper()
    strat_names = ["sequential", "threading", "multiprocessing"]

    if "A" in stages:
        print("\n== Tahap A: perbandingan strategi (konfigurasi baseline) ==", flush=True)
        go("warm", "A_warmup", "sequential")  # pemanasan cuDNN/driver, tidak dihitung
        results.pop()
        for rep in range(repeats):
            for s in strat_names:
                go("A", f"A_{s}_r{rep}", s, variant=s, rep=rep)

    if "B" in stages:
        print("\n== Tahap B: ablasi optimasi VRAM (sequential agar atribusi memori bersih) ==", flush=True)
        go("prime", "B_prime", "sequential", use_cache=True)  # isi decode cache
        results.pop()
        variants = {"baseline": {}, "batch_32": dict(bs=32), "amp_fp16": dict(amp=True),
                    "release_cache": dict(release=True), "decode_cache": dict(use_cache=True),
                    "dedup": dict(dedup=True),
                    "semua": dict(bs=32, amp=True, release=True, use_cache=True, dedup=True)}
        for v, over in variants.items():
            go("B", f"B_{v}", "sequential", variant=v, **over)

    if "C" in stages:
        print("\n== Tahap C: strategi dengan semua optimasi ==", flush=True)
        go("prime", "C_prime", "sequential", use_cache=True)
        results.pop()
        for rep in range(repeats):
            for s in strat_names:
                go("C", f"C_{s}_r{rep}", s, variant=s, rep=rep,
                   bs=32, amp=True, release=True, use_cache=True, dedup=True)

    if "D" in stages:
        print("\n== Tahap D: failure handling (OOM + input rusak disisipkan) ==", flush=True)
        for s in ["threading", "multiprocessing"]:
            go("D", f"D_{s}", s, variant=s, inject=True)

    Path(out, "results.json").write_text(json.dumps(dict(env=env, results=results), indent=1))
    write_report(results, env, out)
    print(f"\nSelesai. Semua keluaran ada di folder: {out}/", flush=True)


def group(results, stage):
    d = {}
    for r in results:
        if r["stage"] == stage:
            d.setdefault(r["variant"], []).append(r)
    return d


def write_report(results, env, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    md = [f"# Hasil eksperimen\n\nLingkungan: `{json.dumps(env)}`\n"]
    A, B, C, D = (group(results, s) for s in "ABCD")
    colors = {"sequential": "#8c8c8c", "threading": "#e8892b", "multiprocessing": "#2f6fd1"}

    def stat(g, k, key):
        return avg([r.get(key) for r in g[k]])

    # ---- Tabel A + grafik
    if A:
        seq = stat(A, "sequential", "makespan_s")
        rows, names = [], [s for s in ["sequential", "threading", "multiprocessing"] if s in A]
        for s in names:
            rows.append([s, A[s][0]["cfg"]["workers"], fmt(stat(A, s, "makespan_s")),
                         fmt(seq / stat(A, s, "makespan_s"), 2) + "x", fmt(stat(A, s, "startup_s")),
                         fmt(stat(A, s, "smi_peak_delta_mib"), 0), fmt(stat(A, s, "smi_peak_mib"), 0),
                         fmt(stat(A, s, "peak_alloc_mib"), 0), fmt(stat(A, s, "gpu_util_mean")),
                         fmt(stat(A, s, "cpu_mean")), fmt(stat(A, s, "latency_high_s")),
                         fmt(stat(A, s, "latency_all_s"))])
        md.append("## Tabel 1. Perbandingan strategi (baseline: bs=64, fp32)\n")
        md.append(md_table(["Strategi", "Worker", "Makespan (s)", "Speedup", "Startup (s)",
                            "VRAM naik nvidia-smi (MiB)", "VRAM total nvidia-smi (MiB)",
                            "Peak allocated torch (MiB)", "GPU util (%)", "CPU (%)",
                            "Latensi prio-0 (s)", "Latensi rata-rata (s)"], rows))
        fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
        for i, (key, title) in enumerate([("makespan_s", "Waktu eksekusi total (s)"),
                                          ("smi_peak_delta_mib", "Kenaikan VRAM, nvidia-smi (MiB)"),
                                          ("latency_high_s", "Latensi task prioritas tinggi (s)")]):
            vals = [stat(A, s, key) or 0 for s in names]
            ax[i].bar(names, vals, color=[colors[s] for s in names])
            ax[i].set_title(title, fontsize=10)
            for j, v in enumerate(vals):
                ax[i].text(j, v, f"{v:.0f}" if v > 50 else f"{v:.1f}", ha="center", va="bottom", fontsize=9)
            ax[i].tick_params(axis="x", labelsize=8)
        fig.tight_layout()
        fig.savefig(out / "fig1_strategi.png", dpi=160)
        plt.close(fig)

    # ---- Tabel B + grafik
    if B:
        base = stat(B, "baseline", "peak_alloc_mib")
        rows = []
        for v, g in B.items():
            pa = stat(B, v, "peak_alloc_mib")
            rows.append([v, fmt(stat(B, v, "makespan_s")), fmt(pa, 0), fmt(stat(B, v, "peak_reserved_mib"), 0),
                         fmt(stat(B, v, "reserved_after_mean_mib"), 0), fmt(stat(B, v, "smi_mean_delta_mib"), 0),
                         "-" if (pa is None or base is None) else f"{(1 - pa / base) * 100:.0f}%"])
        md.append("\n## Tabel 2. Ablasi optimasi (sequential)\n")
        md.append(md_table(["Varian", "Makespan (s)", "Peak allocated (MiB)", "Peak reserved (MiB)",
                            "Reserved setelah task (MiB)", "Rata-rata VRAM naik smi (MiB)",
                            "Penurunan peak allocated"], rows))
        fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
        vs = list(B)
        ax[0].bar(vs, [stat(B, v, "peak_alloc_mib") or 0 for v in vs], color="#2f6fd1")
        ax[0].set_title("Peak allocated VRAM (MiB)", fontsize=10)
        ax[1].bar(vs, [stat(B, v, "makespan_s") for v in vs], color="#e8892b")
        ax[1].set_title("Waktu eksekusi total (s)", fontsize=10)
        for x_ in ax:
            x_.tick_params(axis="x", labelrotation=30, labelsize=8)
        fig.tight_layout()
        fig.savefig(out / "fig2_ablasi.png", dpi=160)
        plt.close(fig)

    # ---- Tabel C + grafik
    if A and C:
        rows = []
        for s in [s for s in ["sequential", "threading", "multiprocessing"] if s in A and s in C]:
            t0_, t1_ = stat(A, s, "makespan_s"), stat(C, s, "makespan_s")
            m0, m1 = stat(A, s, "smi_peak_delta_mib"), stat(C, s, "smi_peak_delta_mib")
            rows.append([s, fmt(t0_), fmt(t1_), f"{(1 - t1_ / t0_) * 100:.0f}%",
                         fmt(m0, 0), fmt(m1, 0), "-" if not (m0 and m1) else f"{(1 - m1 / m0) * 100:.0f}%"])
        md.append("\n## Tabel 3. Sebelum vs sesudah optimasi (bs=32, AMP, release, decode cache, dedup)\n")
        md.append(md_table(["Strategi", "Waktu sebelum (s)", "Waktu sesudah (s)", "Hemat waktu",
                            "VRAM naik sebelum (MiB)", "VRAM naik sesudah (MiB)", "Hemat VRAM"], rows))
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
        ss = [r[0] for r in rows]
        for i, key in enumerate(["makespan_s", "smi_peak_delta_mib"]):
            xs = np.arange(len(ss))
            ax[i].bar(xs - 0.2, [stat(A, s, key) or 0 for s in ss], 0.4, label="baseline", color="#8c8c8c")
            ax[i].bar(xs + 0.2, [stat(C, s, key) or 0 for s in ss], 0.4, label="optimasi", color="#2f6fd1")
            ax[i].set_xticks(xs)
            ax[i].set_xticklabels(ss, fontsize=8)
            ax[i].set_title(["Waktu eksekusi total (s)", "Kenaikan VRAM, nvidia-smi (MiB)"][i], fontsize=10)
            ax[i].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "fig3_sebelum_sesudah.png", dpi=160)
        plt.close(fig)

    # ---- Tabel D
    if D:
        md.append("\n## Tabel 4. Failure handling (task gagal tidak mengganggu task lain)\n")
        for s, g in D.items():
            rows = [[r["name"], r["priority"], r["status"], r.get("bs_used", "-"), r.get("device", "-"),
                     fmt(r.get("latency_s")), (r.get("error") or "-")[:70]] for r in g[0]["records"]]
            md.append(f"\n**{s}**\n")
            md.append(md_table(["Task", "Prio", "Status (error flag)", "Batch dipakai", "Device",
                                "Latensi (s)", "Error"], rows))
    Path(out, "report_tables.md").write_text("\n".join(md))
    print("\n" + "\n".join(md))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--child", help=argparse.SUPPRESS)
    ap.add_argument("--data", help="folder Rice_Image_Dataset (berisi folder per kelas)")
    ap.add_argument("--synthetic", action="store_true", help="data palsu untuk uji kode")
    ap.add_argument("--out", default="lab_out")
    ap.add_argument("--images", type=int, default=1200, help="gambar per task")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=2, help="ulangan tahap A dan C")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--procs", type=int, default=2, help="jumlah proses (Colab: 2 core CPU)")
    ap.add_argument("--slots", type=int, default=2, help="nilai semaphore GPU")
    ap.add_argument("--oom-bs", type=int, default=4096, help="batch size sengaja kebesaran (tahap D)")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--stages", default="ABCD")
    ap.add_argument("--quick", action="store_true", help="300 gambar/task, 1 epoch, 1 ulangan")
    a = ap.parse_args()
    if a.child:
        child_main(Cfg(**json.loads(a.child)))
        return
    if not a.data and not a.synthetic:
        ap.error("isi --data atau pakai --synthetic")
    orchestrate(a)


if __name__ == "__main__":
    main()
