"""Run a PPU benchmark only while no unrelated compute process is present."""
import argparse
import json
from pathlib import Path
import subprocess
import time


def output(command):
    return subprocess.check_output(command, universal_newlines=True).strip()


def gpu_command(gpu):
    return ["ppu-smi"] + (["-i", str(gpu)] if gpu is not None else [])


def processes(gpu=None):
    rows = output(gpu_command(gpu) + ["--query-compute-apps=pid", "--format=csv,noheader,nounits"])
    return {int(row.strip()) for row in rows.splitlines() if row.strip().isdigit()}


def owned(container):
    rows = output(["docker", "top", container, "-eo", "pid"])
    return {int(row.strip()) for row in rows.splitlines() if row.strip().isdigit()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--container", required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--gpu-index", type=int)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("a container command is required after --")
    if args.log.exists():
        parser.error("refusing to overwrite an existing log")
    if args.gpu_index is not None and args.gpu_index < 0:
        parser.error("GPU index must be non-negative")
    if processes(args.gpu_index):
        raise SystemExit("Selected PPU busy; not starting")
    before = output(gpu_command(args.gpu_index))
    known = owned(args.container)
    with args.log.open("w") as stream:
        process = subprocess.Popen(["docker", "exec", args.container] + command,
                                   stdout=stream, stderr=subprocess.STDOUT)
        try:
            while process.poll() is None:
                known |= owned(args.container)
                active = processes(args.gpu_index)
                known |= owned(args.container)
                foreign = active - known
                if foreign:
                    raise RuntimeError("Another PPU job appeared: {}".format(sorted(foreign)))
                time.sleep(0.5)
            code = process.wait()
        except BaseException:
            subprocess.call(["docker", "stop", "--time", "3", args.container])
            process.wait()
            raise
    args.log.with_suffix(".availability.json").write_text(json.dumps({
        "before": before, "after": output(gpu_command(args.gpu_index)), "returncode": code,
        "gpu_index": args.gpu_index,
        "command": command, "container": args.container,
    }, indent=2) + "\n")
    text = args.log.read_text()
    print(text[-12000:] if code else "\n".join(line for line in text.splitlines() if line.startswith("{")))
    if code:
        raise SystemExit(code)


if __name__ == "__main__":
    main()
