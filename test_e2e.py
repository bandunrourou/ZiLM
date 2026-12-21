# -*- coding: utf-8 -*-
"""
mini-llm-cj 端到端测试：训练 -> 保存 -> 加载 -> 生成

验证内容：
  1. 训练能跑通，loss 明显下降，无 NaN/Inf
  2. 参数文件正确保存（行数 = 参数量）
  3. 加载参数后能生成，且不是乱码（捕获 loadParams 类 bug）
  4. 测试结束后自动恢复测试前的正式权重（保护 1200 步训练成果）

用法：
    python test_e2e.py                # 默认训练 200 步
    python test_e2e.py --steps 400    # 自定义训练步数
    python test_e2e.py --keep         # 保留测试训练出的权重（默认恢复）
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
EXE = os.path.join(HERE, "mini_llm.exe")
PARAM = os.path.join(HERE, "params.txt")
BACKUP = os.path.join(HERE, "params.txt.testbak")

# 单层 Transformer D=48 T=24 单头，词表 58 的参数总量
EXPECTED_PARAM_COUNT = 32448


def run(cmd, timeout=1800):
    """运行命令，返回 (exit_code, 合并输出)"""
    proc = subprocess.run(
        cmd, cwd=HERE, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=timeout,
    )
    return proc.returncode, proc.stdout + proc.stderr


def main():
    ap = argparse.ArgumentParser(description="mini-llm-cj 端到端测试")
    ap.add_argument("--steps", type=int, default=200, help="训练步数（默认 200）")
    ap.add_argument("--keep", action="store_true", help="保留测试训练出的权重")
    args = ap.parse_args()

    if not os.path.isfile(EXE):
        print("找不到 mini_llm.exe，请先编译：")
        print("  cjc tensor.cj model.cj data.cj main.cj -o mini_llm.exe")
        return 1

    print("=" * 64)
    print("端到端测试：训练 %d 步 -> 保存 -> 加载 -> 生成" % args.steps)
    print("=" * 64)

    results = []

    def check(cond, msg):
        ok = bool(cond)
        results.append((ok, msg))
        print("  [%s] %s" % ("PASS" if ok else "FAIL", msg))
        return ok

    # 备份正式权重（测试训练会覆盖 params.txt）
    had_backup = os.path.isfile(PARAM)
    if had_backup:
        shutil.copy2(PARAM, BACKUP)
        print("已备份正式权重 -> %s" % os.path.basename(BACKUP))

    try:
        # ---------- 阶段 1：训练 ----------
        print("\n[1/2] 训练 %d 步 ..." % args.steps)
        t0 = time.time()
        rc, out = run([EXE, "--steps", str(args.steps)])
        elapsed = time.time() - t0
        print(out.strip())
        print("（训练耗时 %.1f 秒）" % elapsed)

        check(rc == 0, "训练进程正常退出（exit code 0）")
        check("语料:" in out and "词表:" in out, "语料读取与分词器构建成功")
        check("开始训练:" in out, "训练循环启动")
        check("参数已保存" in out, "训练后参数保存成功")
        check("NaN" not in out and "Inf" not in out, "训练过程无 NaN / Inf 数值崩溃")

        # 解析 loss 下降趋势
        losses = re.findall(r"loss\s+([0-9]+\.[0-9]+)", out)
        if len(losses) >= 2:
            first, last = float(losses[0]), float(losses[-1])
            check(last < first, "loss 下降：%.3f -> %.3f" % (first, last))
        else:
            check(False, "至少记录到 2 个 loss 采样点")

        # 校验参数文件行数
        if os.path.isfile(PARAM):
            with open(PARAM, "r", encoding="utf-8") as f:
                count = sum(1 for line in f if line.strip())
            check(count == EXPECTED_PARAM_COUNT,
                  "参数文件行数正确：%d（期望 %d）" % (count, EXPECTED_PARAM_COUNT))
        else:
            check(False, "参数文件已生成")

        # ---------- 阶段 2：加载生成 ----------
        print("\n[2/2] 加载参数并生成 ...")
        rc2, out2 = run([EXE, "--generate"])
        print(out2.strip())

        check(rc2 == 0, "生成进程正常退出（exit code 0）")
        check("已加载参数" in out2, "参数加载成功")
        check("=== 生成样例 ===" in out2, "生成样例输出存在")

        # 提取生成文本，验证非乱码
        gen = out2.split("=== 生成样例 ===")[-1].strip()
        check(len(gen) > 20, "生成文本非空（%d 字符）" % len(gen))
        distinct = set(gen)
        check(len(distinct) > 10,
              "生成文本字符多样（%d 种字符，排除全同字符乱码）" % len(distinct))
        check(any(c.isalpha() for c in gen), "生成文本包含英文字母")

    finally:
        # 恢复正式权重（除非用户要求保留）
        if args.keep:
            print("\n--keep 已指定：保留本次测试训练出的权重")
        elif had_backup and os.path.isfile(BACKUP):
            shutil.copy2(BACKUP, PARAM)
            os.remove(BACKUP)
            print("\n已恢复测试前的正式权重 params.txt")

    # ---------- 汇总 ----------
    passed = sum(1 for ok, _ in results if ok)
    total = len(results)
    print("\n" + "=" * 64)
    print("测试结果：%d/%d 通过" % (passed, total))
    if passed == total:
        print("[OK] 端到端测试全部通过：训练 -> 保存 -> 加载 -> 生成 链路正常")
    else:
        print("[FAIL] 存在失败项：")
        for ok, msg in results:
            if not ok:
                print("   - " + msg)
    print("=" * 64)
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
