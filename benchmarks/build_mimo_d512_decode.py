"""Build a native benchmark library from a production D512 source tree."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wrapper", type=Path)
    args = parser.parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    sdk = Path(os.environ.get("PPU_SDK", "/usr/local/PPU_SDK"))
    compiler = sdk / "CUDA_SDK/bin/nvcc"
    wrapper = (args.wrapper or Path(__file__).resolve().parent / "csrc/mimo_d512_decode_bench.cu").resolve()
    actlize = source / "csrc/actlize/include"
    if not (actlize / "cute/tensor.hpp").is_file():
        parser.error("Initialize the source repository's Actlize submodule first")
    output.parent.mkdir(parents=True, exist_ok=True)
    compiler_options = [
        "ppu-max-vreg-count=256", "ppu-sink-matrix-addr=true",
        "ppu-max-alloca-byte-size=320", "ppu-sink-async-addr=true",
        "ppu-sink-load-addr=true", "ppu-sink-store-addr=true",
        "ppu-alloca-half-ldst-simplify=true", "ppu-volatile-yield=false",
        "sort-copy-before-coalesce=true",
    ]
    command = [
        str(compiler), "-O3", "-std=c++17", "-arch=sm_89", "--threads", "1",
        "--use_fast_math", "--resource-usage", "-lineinfo",
        "--ftemplate-backtrace-limit=0", "-DCUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED",
        "-DCUTLASS_ENABLE_GDC_FOR_SM90", "-DCUTLASS_DEBUG_TRACE_LEVEL=0", "-DNDEBUG",
        "-DUSE_PPU", "-DUSE_AIU=1", "-DFLASHATTENTION_DISABLE_SM90",
        "-DFLASHATTENTION_DISABLE_SM86", "-DFLASHATTENTION_DISABLE_CLUSTER",
        "--shared", "-Xcompiler=-fPIC", "-I" + str(source / "hopper"),
        "-I" + str(actlize), "-I" + str(sdk / "include"),
        *(flag for option in compiler_options for flag in ("-mllvm", "-" + option)),
        str(wrapper), "-L" + str(sdk / "lib"), "-lhggc", "-lhggcrt1", "-o", str(output),
    ]
    environment = os.environ.copy()
    environment["CPATH"] = str(sdk / "include") + ":" + str(sdk / "include/cccl") + ":" + environment.get("CPATH", "")
    environment["CUDA_VISIBLE_DEVICES"] = ""
    log = output.with_suffix(".build.log")
    with log.open("w") as stream:
        result = subprocess.run(command, env=environment, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        print(log.read_text()[-16000:])
    result.check_returncode()
    revision = subprocess.run(["git", "-c", "safe.directory=" + str(source), "-C", str(source),
                               "rev-parse", "HEAD"], text=True, stdout=subprocess.PIPE, check=True).stdout.strip()
    files = [source / "hopper/flash_fwd_d512_swa.cu", source / "hopper/flash_fwd_d512_swa.h", wrapper]
    decode_wrapper = Path(__file__).resolve().parent / "csrc/mimo_d512_decode_bench.cu"
    if decode_wrapper != wrapper:
        files.append(decode_wrapper)
    manifest = {
        "source": str(source), "revision": revision, "command": command,
        "sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in files},
        "library_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }
    output.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(output, flush=True)


if __name__ == "__main__":
    main()
