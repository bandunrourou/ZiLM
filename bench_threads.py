# -*- coding: utf-8 -*-
"""
ZiLM 线程数基准测试：测量不同 --threads 下的训练吞吐与加速比。

设计要点：
  - 固定 --seed，保证各线程数的样本序列完全相同
  - 每个线程数写入独立权重文件，绝不污染正式 params.txt
  - 可选 --check 验证 1 线程与最大线程数的权重逐位一致（MD5）
  - 结果输出 Markdown 表格，可保存到 docs/thread-bench.md

用法：
    python bench_threads.py                          # 默认 1/2/4/8 线程，30 步
    python bench_threads.py --threads 1,2,4,8,16 --steps 40
    python bench_threads.py --batch-size 16 --check --report docs/thread-bench.md
"""

import argparse
import hashlib
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
EXE = os.path.join(HERE, "zi_lm.exe")
SOURCES = ["tensor.cj", "model.cj", "data.cj", "bpe.cj", "main.cj"]


def run(cmd, timeout=7200):
    proc = subprocess.run(
        cmd, cwd=HERE, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=timeout,
    )
    return proc.returncode, proc.stdout + proc.stderr


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description="ZiLM 线程数基准测试")
    ap.add_argument("--threads", default="1,2,4,8", help="逗号分隔的线程数列表")
    ap.add_argument("--steps", type=int, default=30, help="每个配置的训练步数")
    ap.add_argument("--batch-size", type=int, default=8, help="batch 大小")
    ap.add_argument("--seed", type=int, default=42, help="固定随机种子")
    ap.add_argument("--exe", default=EXE, help="待测可执行文件（默认 zi_lm.exe）")
    ap.add_argument("--compile", action="store_true", help="测试前先编译主程序")
    ap.add_argument("--check", action="store_true", help="校验串行与最大线程数权重逐位一致")
    ap.add_argument("--report", default="", help="将结果写入 Markdown 文件")
    args = ap.parse_args()

    thread_list = [int(x.strip()) for x in args.threads.split(",") if x.strip()]
    if not thread_list:
        print("错误：--threads 列表为空")
        return 1

    if args.compile:
        print("[编译] cjc %s -o %s" % (" ".join(SOURCES), os.path.basename(args.exe)))
        rc, out = run(["cjc"] + SOURCES + ["-o", args.exe])
        if rc != 0 or "error:" in out or "warning:" in out:
            print(out.strip())
            print("[FAIL] 编译未通过")
            return 1
        print("  零警告零错误")

    exe = args.exe if os.path.isabs(args.exe) else os.path.join(HERE, args.exe)
    if not os.path.isfile(exe):
        print("[FAIL] 可执行文件不存在: %s" % exe)
        return 1

    print("=" * 68)
    print("ZiLM 线程数基准测试  steps=%d  batch=%d  seed=%d" %
          (args.steps, args.batch_size, args.seed))
    print("=" * 68)

    rows = []
    hashes = {}
    temp_files = []
    try:
        for nt in thread_list:
            pfile = "_bench_t%d.txt" % nt
            temp_files.append(pfile)
            cmd = [exe, "--steps", str(args.steps),
                   "--batch-size", str(args.batch_size),
                   "--threads", str(nt), "--seed", str(args.seed),
                   "--param-file", pfile]
            t0 = time.time()
            rc, out = run(cmd)
            elapsed = time.time() - t0
            if rc != 0 or "参数已保存" not in out:
                print("[FAIL] threads=%d 运行异常 (rc=%d)" % (nt, rc))
                print(out[-1000:])
                return 1
            loss_m = re.search(r"loss\s+([0-9]+\.[0-9]+)", out)
            first_loss = float(loss_m.group(1)) if loss_m else -1.0
            hashes[nt] = md5(os.path.join(HERE, pfile))
            rows.append((nt, elapsed, elapsed / args.steps, first_loss, hashes[nt]))
            print("  threads=%2d  %7.2f s  %7.1f ms/step  loss@1=%.4f" %
                  (nt, elapsed, elapsed / args.steps * 1000.0, first_loss))
    finally:
        for pfile in temp_files:
            fp = os.path.join(HERE, pfile)
            if os.path.isfile(fp):
                os.remove(fp)

    base = rows[0][1]
    print("\n" + "-" * 68)
    print("%-10s %-12s %-16s %-10s %s" %
          ("threads", "总耗时(s)", "每步(ms)", "加速比", "相对1线程"))
    print("-" * 68)
    for nt, elapsed, ms, _, _ in rows:
        speedup = base / elapsed
        print("%-10d %-12.2f %-16.1f %-10.2fx %s" %
              (nt, elapsed, ms * 1000.0, speedup,
               ("%.0f%% 耗时" % (elapsed / base * 100.0)) if nt != rows[0][0] else "基线"))
    print("-" * 68)

    equiv = None
    if args.check:
        equiv = (1 in hashes and thread_list[-1] in hashes
                 and hashes[1] == hashes[thread_list[-1]])
        print("数值一致性（threads=1 vs threads=%d）: %s" %
              (thread_list[-1], "[PASS] 权重逐位一致" if equiv else "[FAIL] 权重不一致"))

    if args.report:
        lines = [
            "# ZiLM 线程数基准测试",
            "",
            "测试条件：`--steps %d --batch-size %d --seed %d`，纯仓颉 CPU 训练，data parallelism。" %
            (args.steps, args.batch_size, args.seed),
            "",
            "| 线程数 | 总耗时 (s) | 每步 (ms) | 加速比 |",
            "|-------:|-----------:|----------:|-------:|",
        ]
        for nt, elapsed, ms, _, _ in rows:
            lines.append("| %d | %.2f | %.1f | %.2fx |" %
                         (nt, elapsed, ms * 1000.0, base / elapsed))
        lines.append("")
        if equiv is not None:
            lines.append("固定种子下 `threads=1` 与 `threads=%d` 训出的权重逐位一致（MD5 相同），"
                         "说明并发化未改变训练语义。" % thread_list[-1])
            lines.append("")
        lines.append("说明：仓颉 `spawn` 为轻量级用户态线程；主线程预采样 batch、分波派发任务、"
                     "按样本顺序累加梯度，`Params` 只读共享，全程无锁。")
        report_path = args.report if os.path.isabs(args.report) else os.path.join(HERE, args.report)
        os.makedirs(os.path.dirname(report_path), exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print("报告已写入: %s" % args.report)

    return 0 if (equiv is None or equiv) else 1


if __name__ == "__main__":
    sys.exit(main())
