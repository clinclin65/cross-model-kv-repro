#!/home/clin/.conda/envs/kv_repro/bin/python
"""Wait for a GPU with enough free memory, then load and hold Qwen3-8B/4B.

Examples:
  ./gpu_model_watch.py check
  ./gpu_model_watch.py run
  ./gpu_model_watch.py start
  ./gpu_model_watch.py status
  ./gpu_model_watch.py stop
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


GIB = 1024**3
SIZE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([KMGT]?)(?:I?B)?\s*$", re.I)
PROJECT_ROOT = Path(__file__).resolve().parent
RUNTIME_ROOT = Path("/tmp/缓存/cross_model_kv_repro/gpu_model_watch")
STATE_PATH = RUNTIME_ROOT / "state.json"
PID_PATH = RUNTIME_ROOT / "worker.pid"
LOCK_PATH = RUNTIME_ROOT / "worker.lock"
LOG_PATH = RUNTIME_ROOT / "worker.log"

SENDER_PATH = "/mnt/Data/multi-agent/Qwen/Qwen3-4B"
RECEIVER_PATH = "/mnt/Data/multi-agent/Qwen/Qwen3-8B"
MAPPER_PATH = str(PROJECT_ROOT / "runs/mapper_k12_n500")


def parse_size(value: str | int) -> int:
    if isinstance(value, int):
        return value
    match = SIZE_RE.match(value)
    if not match:
        raise argparse.ArgumentTypeError(
            f"invalid size {value!r}; examples: 26G, 30GiB"
        )
    suffix = match.group(2).upper()
    multiplier = {
        "": 1,
        "K": 1024,
        "M": 1024**2,
        "G": GIB,
        "T": 1024 * GIB,
    }[suffix]
    result = int(float(match.group(1)) * multiplier)
    if result <= 0:
        raise argparse.ArgumentTypeError("size must be greater than zero")
    return result


def parse_gpu_ids(value: str) -> list[int]:
    try:
        result = sorted({int(item.strip()) for item in value.split(",") if item.strip()})
    except ValueError as exc:
        raise argparse.ArgumentTypeError("GPU IDs must be comma-separated integers") from exc
    if not result:
        raise argparse.ArgumentTypeError("at least one GPU ID is required")
    return result


def human_bytes(value: int | None) -> str:
    if value is None:
        return "?"
    return f"{value / GIB:.2f} GiB"


def timestamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(message: str) -> None:
    print(f"{timestamp()} [{os.getpid()}] {message}", flush=True)


def configure_process_environment() -> None:
    cache_root = Path("/tmp/缓存/cross_model_kv_repro")
    for name in ("hf", "tmp", "torch", "inductor", "triton"):
        (cache_root / name).mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(cache_root / "hf"))
    os.environ.setdefault("HF_HUB_CACHE", str(cache_root / "hf" / "hub"))
    os.environ.setdefault("TMPDIR", str(cache_root / "tmp"))
    os.environ.setdefault("TMP", str(cache_root / "tmp"))
    os.environ.setdefault("TEMP", str(cache_root / "tmp"))
    os.environ.setdefault("TORCH_HOME", str(cache_root / "torch"))
    os.environ.setdefault("TRITON_CACHE_DIR", str(cache_root / "triton"))
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(cache_root / "inductor"))
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def query_gpus(gpu_ids: list[int]) -> list[dict[str, Any]]:
    environment = os.environ.copy()
    environment.pop("CUDA_VISIBLE_DEVICES", None)
    command = [
        "nvidia-smi",
        "--query-gpu=index,uuid,name,memory.total,memory.free,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    completed = subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
        env=environment,
    )
    selected = set(gpu_ids)
    result: list[dict[str, Any]] = []
    for line in completed.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 7:
            continue
        try:
            gpu = {
                "index": int(fields[0]),
                "uuid": fields[1],
                "name": fields[2],
                "total_bytes": int(fields[3]) * 1024**2,
                "free_bytes": int(fields[4]) * 1024**2,
                "used_bytes": int(fields[5]) * 1024**2,
                "utilization": int(fields[6]),
            }
        except ValueError:
            continue
        if gpu["index"] in selected:
            result.append(gpu)
    return sorted(result, key=lambda gpu: gpu["index"])


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(temporary, path)


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def read_pid() -> int | None:
    try:
        return int(PID_PATH.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def pid_is_worker(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except (OSError, ProcessLookupError):
        return False
    script = str(Path(__file__).resolve()).encode()
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        joined = b"\0".join(cmdline)
        return script in joined and b"gpu_model_watch.py" in joined
    except OSError:
        completed = subprocess.run(
            ["ps", "-p", str(pid), "-o", "args="],
            capture_output=True,
            text=True,
        )
        return (
            script.decode(errors="replace") in completed.stdout
            and "gpu_model_watch.py" in completed.stdout
        )


class ModelHolder:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.stop_requested = False
        self.current_gpu: dict[str, Any] | None = None
        self.models: dict[str, Any] = {}
        self.mapper: Any = None
        self.torch: Any = None
        self.phase = "waiting"
        self.last_error: str | None = None
        self.last_devices: list[dict[str, Any]] = []
        self.start_time = timestamp()
        self._lock_handle: Any = None

    def request_stop(self, _signum: int, _frame: Any) -> None:
        self.stop_requested = True

    def acquire_lock(self) -> None:
        RUNTIME_ROOT.mkdir(parents=True, exist_ok=True)
        self._lock_handle = LOCK_PATH.open("a+", encoding="utf-8")
        try:
            fcntl.flock(
                self._lock_handle.fileno(),
                fcntl.LOCK_EX | fcntl.LOCK_NB,
            )
        except BlockingIOError as exc:
            raise RuntimeError("another gpu_model_watch worker is already running") from exc
        PID_PATH.write_text(f"{os.getpid()}\n", encoding="utf-8")

    def memory_snapshot(self) -> dict[str, int | None]:
        if self.torch is None or not self.models:
            return {
                "allocated_bytes": None,
                "reserved_bytes": None,
                "free_bytes": None,
            }
        free, _total = self.torch.cuda.mem_get_info()
        return {
            "allocated_bytes": int(self.torch.cuda.memory_allocated()),
            "reserved_bytes": int(self.torch.cuda.memory_reserved()),
            "free_bytes": int(free),
        }

    def state(self) -> dict[str, Any]:
        return {
            "pid": os.getpid(),
            "active": True,
            "phase": self.phase,
            "started_at": self.start_time,
            "updated_at": timestamp(),
            "min_free_bytes": self.args.min_free,
            "interval_seconds": self.args.interval,
            "gpu_ids": self.args.gpus,
            "gpu": self.current_gpu,
            "models": {
                "Qwen3-8B": self.args.receiver,
                "Qwen3-4B": self.args.sender,
            },
            "mapper": None if self.args.skip_mapper else self.args.mapper,
            "loaded": sorted(self.models),
            "mapper_loaded": self.mapper is not None,
            "memory": self.memory_snapshot(),
            "devices": self.last_devices,
            "last_error": self.last_error,
        }

    def save_state(self) -> None:
        atomic_write_json(STATE_PATH, self.state())

    def wait_for_gpu(self) -> dict[str, Any] | None:
        devices = query_gpus(self.args.gpus)
        self.last_devices = devices
        candidates = [
            gpu for gpu in devices if gpu["free_bytes"] >= self.args.min_free
        ]
        if self.current_gpu is not None:
            candidates = [
                gpu for gpu in candidates if gpu["uuid"] == self.current_gpu["uuid"]
            ]
        self.save_state()
        if not candidates:
            summary = ", ".join(
                f"GPU{gpu['index']}={human_bytes(gpu['free_bytes'])}"
                for gpu in devices
            )
            log(
                f"waiting for {human_bytes(self.args.min_free)} free: {summary}"
            )
            return None
        candidate = max(candidates, key=lambda gpu: gpu["free_bytes"])
        self.current_gpu = candidate
        return candidate

    def load_stack(self, gpu: dict[str, Any]) -> None:
        self.phase = "loading"
        self.last_error = None
        self.save_state()
        log(
            f"GPU{gpu['index']} has {human_bytes(gpu['free_bytes'])} free; "
            "loading model stack"
        )
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu["uuid"]
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

        import torch
        from transformers import AutoModelForCausalLM

        self.torch = torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable after selecting the GPU")
        torch.cuda.set_device(0)
        torch.cuda.empty_cache()

        # Load the larger model first. Both models are resident on the same card.
        for name, path in (
            ("Qwen3-8B", self.args.receiver),
            ("Qwen3-4B", self.args.sender),
        ):
            log(f"loading {name} from {path}")
            model = AutoModelForCausalLM.from_pretrained(
                path,
                local_files_only=True,
                dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
                attn_implementation="eager",
            )
            model = model.to("cuda:0")
            model.eval()
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            self.models[name] = model
            self.save_state()
            log(
                f"{name} loaded; allocated={human_bytes(torch.cuda.memory_allocated())}"
            )

        if not self.args.skip_mapper:
            sys.path.insert(0, str(PROJECT_ROOT / "repos/kvtransfer/src"))
            from kvtransfer.mapper import Mapper

            log(f"loading mapper from {self.args.mapper}")
            self.mapper = Mapper.load(
                self.args.mapper,
                device=torch.device("cuda:0"),
                dtype=torch.bfloat16,
            )
            log(
                f"M4 loaded; allocated={human_bytes(torch.cuda.memory_allocated())}"
            )

        self.phase = "holding"
        self.last_error = None
        self.save_state()
        free, _total = torch.cuda.mem_get_info()
        log(
            f"stack ready on GPU{gpu['index']} ({gpu['uuid']}); "
            f"allocated={human_bytes(torch.cuda.memory_allocated())}, "
            f"reserved={human_bytes(torch.cuda.memory_reserved())}, "
            f"device_free={human_bytes(free)}"
        )

    def unload_stack(self) -> None:
        self.mapper = None
        self.models.clear()
        if self.torch is not None:
            self.torch.cuda.empty_cache()

    def run(self) -> int:
        configure_process_environment()
        self.acquire_lock()
        signal.signal(signal.SIGTERM, self.request_stop)
        signal.signal(signal.SIGINT, self.request_stop)
        self.phase = "waiting"
        self.save_state()
        log(
            f"worker started; devices={self.args.gpus}, "
            f"min_free={human_bytes(self.args.min_free)}, "
            f"interval={self.args.interval:g}s"
        )
        try:
            while not self.stop_requested:
                if self.phase == "waiting":
                    candidate = self.wait_for_gpu()
                    if candidate is not None:
                        try:
                            self.load_stack(candidate)
                        except Exception as exc:
                            self.last_error = f"{type(exc).__name__}: {exc}"
                            self.phase = "waiting"
                            self.unload_stack()
                            self.save_state()
                            log(f"load failed; released stack: {self.last_error}")
                else:
                    self.save_state()
                deadline = time.monotonic() + self.args.interval
                while time.monotonic() < deadline and not self.stop_requested:
                    time.sleep(min(1.0, deadline - time.monotonic()))
        finally:
            self.phase = "stopping"
            self.save_state()
            self.unload_stack()
            self.phase = "stopped"
            final_state = self.state()
            final_state["active"] = False
            atomic_write_json(STATE_PATH, final_state)
            try:
                PID_PATH.unlink()
            except FileNotFoundError:
                pass
            log("worker stopped")
        return 0


def add_runtime_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--min-free",
        type=parse_size,
        default=parse_size("30G"),
        help="minimum free GPU memory required before loading",
    )
    parser.add_argument(
        "--gpus",
        type=parse_gpu_ids,
        default=[0, 1, 2, 3],
        help="comma-separated GPU indexes",
    )
    parser.add_argument("--interval", type=float, default=10.0)
    parser.add_argument("--sender", default=SENDER_PATH)
    parser.add_argument("--receiver", default=RECEIVER_PATH)
    parser.add_argument("--mapper", default=MAPPER_PATH)
    parser.add_argument(
        "--skip-mapper",
        action="store_true",
        help="load only Qwen3-8B and Qwen3-4B",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Wait for free GPU memory and hold Qwen3-8B/4B plus M4."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    check = subparsers.add_parser("check", help="check GPU memory once")
    check.add_argument("--min-free", type=parse_size, default=parse_size("30G"))
    check.add_argument("--gpus", type=parse_gpu_ids, default=[0, 1, 2, 3])

    run = subparsers.add_parser("run", help="poll and load in foreground")
    add_runtime_arguments(run)

    start = subparsers.add_parser("start", help="start poll/load worker in background")
    add_runtime_arguments(start)

    worker = subparsers.add_parser("_worker")
    add_runtime_arguments(worker)

    subparsers.add_parser("status", help="show worker state")

    stop = subparsers.add_parser("stop", help="stop worker and release GPU memory")
    stop.add_argument("--timeout", type=float, default=90.0)
    return parser


def command_check(args: argparse.Namespace) -> int:
    devices = query_gpus(args.gpus)
    any_ready = False
    for gpu in devices:
        ready = gpu["free_bytes"] >= args.min_free
        any_ready = any_ready or ready
        print(
            f"GPU{gpu['index']}: free={human_bytes(gpu['free_bytes'])}, "
            f"used={human_bytes(gpu['used_bytes'])}, util={gpu['utilization']}%, "
            f"ready={ready}"
        )
    print(f"threshold={human_bytes(args.min_free)}, any_ready={any_ready}")
    return 0


def command_status(_args: argparse.Namespace) -> int:
    pid = read_pid()
    state = read_json(STATE_PATH)
    active = bool(pid and pid_is_worker(pid))
    if state is not None:
        state["active"] = active
        print(json.dumps(state, ensure_ascii=False, indent=2))
    else:
        print(json.dumps({"active": active, "pid": pid}, ensure_ascii=False, indent=2))
    return 0 if active or state else 1


def command_start(args: argparse.Namespace) -> int:
    pid = read_pid()
    if pid and pid_is_worker(pid):
        print(f"worker already running: pid={pid}")
        return 0
    RUNTIME_ROOT.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "_worker",
        "--min-free",
        str(args.min_free),
        "--gpus",
        ",".join(map(str, args.gpus)),
        "--interval",
        str(args.interval),
        "--sender",
        args.sender,
        "--receiver",
        args.receiver,
        "--mapper",
        args.mapper,
    ]
    if args.skip_mapper:
        command.append("--skip-mapper")
    with LOG_PATH.open("a", encoding="utf-8") as output:
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
            env=os.environ.copy(),
        )
    time.sleep(0.5)
    if process.poll() is not None:
        print(f"worker failed to start; inspect {LOG_PATH}", file=sys.stderr)
        return 1
    print(f"worker started: pid={process.pid}")
    print(f"log: {LOG_PATH}")
    print(f"state: {STATE_PATH}")
    return 0


def command_stop(args: argparse.Namespace) -> int:
    pid = read_pid()
    if not pid:
        print("worker is not running")
        return 0
    if not pid_is_worker(pid):
        print(f"stale or unsafe pid file: {pid}; refusing to signal", file=sys.stderr)
        return 1
    os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline:
        if not pid_is_worker(pid):
            print(f"worker stopped: pid={pid}")
            return 0
        time.sleep(0.5)
    print(
        f"worker is still stopping after {args.timeout:g}s; inspect {LOG_PATH}",
        file=sys.stderr,
    )
    return 1


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if getattr(args, "interval", 1.0) <= 0:
        parser.error("--interval must be greater than zero")
    if args.command == "check":
        return command_check(args)
    if args.command == "status":
        return command_status(args)
    if args.command == "start":
        return command_start(args)
    if args.command == "stop":
        return command_stop(args)
    holder = ModelHolder(args)
    return holder.run()


if __name__ == "__main__":
    raise SystemExit(main())
