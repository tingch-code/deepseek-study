#!/usr/bin/env python3
"""环境体检：阶段 0 的"能不能跑"清单。只检查、不安装。

运行
    python3 scripts/env_check.py
"""
import os
import shutil
import subprocess
import sys


def line(name, ok, detail=""):
    print(f"[{'OK ' if ok else 'NG '}] {name:16s} {detail}")


def main():
    print(f"python           {sys.version.split()[0]}  ({sys.executable})")

    try:
        import torch
        mps = getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
        line("torch", True, f"{torch.__version__}  mps={bool(mps)}  cuda={torch.cuda.is_available()}")
    except Exception as e:  # noqa: BLE001
        line("torch", False, f"import 失败：{type(e).__name__}: {str(e)[:120]}")

    try:
        import transformers
        line("transformers", True, transformers.__version__)
    except Exception as e:  # noqa: BLE001
        line("transformers", False, f"{type(e).__name__}")

    ollama = shutil.which("ollama")
    line("ollama", bool(ollama), ollama or "未安装（阶段 0 的 7B 对话需要它，或用 vLLM 替代）")

    for name, host in [("huggingface.co", "https://huggingface.co"),
                       ("hf-mirror.com", "https://hf-mirror.com"),
                       ("github.com", "https://github.com")]:
        t = subprocess.run(["curl", "-s", "-o", "/dev/null", "-w", "%{http_code}",
                            "--max-time", "8", host], capture_output=True, text=True)
        code = t.stdout.strip()
        line(name, code == "200", f"HTTP {code or 'timeout'}")

    out = subprocess.run(["df", "-h", os.path.expanduser("~")], capture_output=True, text=True).stdout
    line("磁盘可用", True, out.strip().splitlines()[-1].split()[3] + " 可用")


if __name__ == "__main__":
    main()
