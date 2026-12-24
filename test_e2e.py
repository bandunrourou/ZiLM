# -*- coding: utf-8 -*-
"""
ZiLM 端到端测试：梯度数值检验 -> 训练 -> 保存 -> 加载 -> 生成

验证内容：
  1. 纯仓颉源码可裸编译（零警告零错误）
  2. 有限差分梯度检验通过（覆盖 RoPE / SwiGLU / 权重绑定全部 13 组参数）
  3. BPE 压缩率 >= 2x，训练 loss 下降，无 NaN/Inf
  4. 参数文件行数与模型参数量一致
  5. 加载参数后能生成非乱码文本（捕获 loadParams 类 bug）
  6. 并发训练（--threads 8）与串行训练（--threads 1）在固定种子下权重逐位一致
  7. 测试结束后自动恢复测试前的正式权重（保护长期训练成果）

用法：
    python test_e2e.py                # 默认训练 100 步
    python test_e2e.py --steps 200    # 自定义训练步数
    python test_e2e.py --keep         # 保留测试训练出的权重（默认恢复）
    python test_e2e.py --skip-gradcheck
"""

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
EXE = os.path.join(HERE, "zi_lm.exe")
GCHECK_EXE = os.path.join(HERE, "gradcheck.exe")
PARAM = os.path.join(HERE, "params.txt")
BACKUP = os.path.join(HERE, "params.txt.testbak")


def run(cmd, timeout=3600):
    """运行命令，返回 (exit_code, 合并输出)"""
    proc = subprocess.run(
        cmd, cwd=HERE, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=timeout,
    )
    return proc.returncode, proc.stdout + proc.stderr


def main():
    ap = argparse.ArgumentParser(description="ZiLM 端到端测试")
    ap.add_argument("--steps", type=int, default=100, help="训练步数（默认 100）")
    ap.add_argument("--keep", action="store_true", help="保留测试训练出的权重")
    ap.add_argument("--skip-gradcheck", action="store_true", help="跳过梯度数值检验")
    args = ap.parse_args()

    results = []

    def check(cond, msg):
        ok = bool(cond)
        results.append((ok, msg))
        print("  [%s] %s" % ("PASS" if ok else "FAIL", msg))
        return ok

    print("=" * 64)
    print("ZiLM 端到端测试：梯度检验 -> 训练 %d 步 -> 保存 -> 加载 -> 生成" % args.steps)
    print("=" * 64)

    # ---------- 阶段 0：编译 ----------
    print("\n[0/3] 编译仓颉源码 ...")
    rc0, out0 = run(["cjc", "tensor.cj", "model.cj", "data.cj", "bpe.cj",
                     "main.cj", "-o", "zi_lm.exe"])
    print(out0.strip() if out0.strip() else "  cjc zi_lm.exe: 无警告无错误")
    check(rc0 == 0 and "error:" not in out0 and "warning:" not in out0,
          "主程序裸编译零警告零错误")

    rc1, out1 = run(["cjc", "tensor.cj", "model.cj", "data.cj",
                     "gradcheck.cj", "-o", "gradcheck.exe"])
    check(rc1 == 0 and "error:" not in out1 and "warning:" not in out1,
          "梯度检验程序裸编译零警告零错误")

    if not args.skip_gradcheck:
        print("\n[梯度检验] 有限差分校验手写反向传播 ...")
        rcg, outg = run([GCHECK_EXE])
        print(outg.strip())
        check(rcg == 0 and "[PASS]" in outg, "13 组参数梯度数值检验通过")

    had_param = os.path.isfile(PARAM)
    if had_param:
        shutil.copy2(PARAM, BACKUP)
        print("\n已备份正式权重 -> %s" % os.path.basename(BACKUP))

    try:
        # ---------- 阶段 1：训练 ----------
        print("\n[1/3] 训练 %d 步 ..." % args.steps)
        t0 = time.time()
        rc, out = run([EXE, "--steps", str(args.steps)])
        elapsed = time.time() - t0
        print(out.strip())
        print("（训练耗时 %.1f 秒）" % elapsed)

        check(rc == 0, "训练进程正常退出（exit code 0）")
        check("语料:" in out and "BPE tokens" in out, "BPE 分词与语料编码成功")
        check("开始训练:" in out, "训练循环启动")
        check("参数已保存" in out, "训练后参数保存成功")
        check("NaN" not in out and "Inf" not in out, "训练过程无 NaN / Inf 数值崩溃")

        m = re.search(r"压缩率\s+([0-9]+\.[0-9]+)x", out)
        check(m is not None and float(m.group(1)) >= 2.0,
              "BPE 压缩率翻倍：%s" % (m.group(1) + "x" if m else "未检出"))
        m = re.search(r"模型参数量:\s+(\d+)", out)
        expected = int(m.group(1)) if m else -1
        check(expected > 0, "模型参数量可解析：%d" % expected)

        losses = re.findall(r"loss\s+([0-9]+\.[0-9]+)", out)
        if len(losses) >= 2:
            first, last = float(losses[0]), float(losses[-1])
            check(last < first, "loss 下降：%.3f -> %.3f" % (first, last))
        else:
            check(False, "至少记录到 2 个 loss 采样点")

        if os.path.isfile(PARAM):
            with open(PARAM, "r", encoding="utf-8") as f:
                count = sum(1 for line in f if line.strip())
            check(count == expected,
                  "参数文件行数正确：%d（期望 %d）" % (count, expected))
        else:
            check(False, "参数文件已生成")

        # ---------- 阶段 2：加载生成 ----------
        print("\n[2/3] 加载参数并生成 ...")
        rc2, out2 = run([EXE, "--generate"])
        print(out2.strip())

        check(rc2 == 0, "生成进程正常退出（exit code 0）")
        check("已加载参数" in out2, "参数加载成功")
        check("=== 生成样例 ===" in out2, "生成样例输出存在")

        gen = out2.split("=== 生成样例 ===")[-1].strip()
        check(len(gen) > 20, "生成文本非空（%d 字符）" % len(gen))
        distinct = set(gen)
        check(len(distinct) > 10,
              "生成文本字符多样（%d 种字符，排除全同字符乱码）" % len(distinct))
        check(any(c.isalpha() for c in gen), "生成文本包含英文字母")

        # ---------- 阶段 3：并发一致性 ----------
        print("\n[3/3] 并发训练与串行训练数值一致性（seed=42, 10 步）...")
        par_files = ["_e2e_par_t1.txt", "_e2e_par_t8.txt"]
        hashes = []
        for nt, pfile in zip((1, 8), par_files):
            rcp, outp = run([EXE, "--steps", "10", "--seed", "42",
                             "--threads", str(nt), "--param-file", pfile])
            check(rcp == 0, "threads=%d 正常退出（exit code 0）" % nt)
            fp = os.path.join(HERE, pfile)
            if os.path.isfile(fp):
                with open(fp, "rb") as f:
                    hashes.append(hashlib.md5(f.read()).hexdigest())
            else:
                hashes.append("")
        check(len(hashes) == 2 and hashes[0] != "" and hashes[0] == hashes[1],
              "并发(8)与串行(1)权重逐位一致（MD5 %s）" % (hashes[0][:12] if hashes else "-"))

    finally:
        for pfile in ["_e2e_par_t1.txt", "_e2e_par_t8.txt"]:
            fp = os.path.join(HERE, pfile)
            if os.path.isfile(fp):
                os.remove(fp)
        if args.keep:
            print("\n--keep 已指定：保留本次测试训练出的权重")
        elif had_param and os.path.isfile(BACKUP):
            shutil.copy2(BACKUP, PARAM)
            os.remove(BACKUP)
            print("\n已恢复测试前的正式权重 params.txt")

    passed = sum(1 for ok, _ in results if ok)
    total = len(results)
    print("\n" + "=" * 64)
    print("测试结果：%d/%d 通过" % (passed, total))
    if passed == total:
        print("[OK] 端到端测试全部通过")
    else:
        print("[FAIL] 存在失败项：")
        for ok, msg in results:
            if not ok:
                print("   - " + msg)
    print("=" * 64)
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
