# ZiLM —— 纯仓颉最小大语言模型

用**仓颉编程语言（Cangjie）**从零实现的最小 decoder-only Transformer，**不依赖任何深度学习框架**——BPE 分词、张量运算、反向传播、AdamW 优化器全部手写，利用 CPU 进行训练。

## 环境

- 仓颉编译器：`cjc` 1.0.6（cjnative），已装于 `D:\Program\Cangjie`
- 零第三方库，仅用标准库 `std.math` / `std.random` / `std.fs` / `std.collection` / `std.convert`

## 模型架构（v2）

| 组件 | 实现 |
|------|------|
| 分词 | **字节级 BPE**，256 基础字节 + 256 条合并规则 = **512 词表**，压缩率 **3.43x** |
| 嵌入 | Token Embedding（位置信息由 RoPE 注入，移除可学习位置编码） |
| 注意力 | 单头因果自注意力 + **RoPE**（旋转位置编码，10000 底数） |
| 归一化 | RMSNorm（手写前向 + 反向） |
| 前馈网络 | **SwiGLU**（`silu(a2@W1+b1) * (a2@W3+b3) @ W2+b2`，隐藏维度 128） |
| 输出 | **权重绑定**：`logits = af @ E^T`，与 Token Embedding 共享矩阵 |
| 优化 | 手写反向传播 + AdamW + warmup/余弦衰减 |
| 生成 | 温度采样自回归生成 |

**规模**：单层 Transformer，D=48，上下文 T=24 tokens（约 82 字节 / 15 个英文词），HIDDEN=128，V=512，共 **50,368 参数**。

## 文件结构

```
ZiLM/
├── tensor.cj        # 手写张量库（矩阵乘/转置/softmax/RMSNorm/SiLU 及梯度）
├── model.cj         # 模型定义、RoPE/SwiGLU/权重绑定、前向、反向传播、AdamW
├── data.cj          # 语料读取与旧版字节分词器（兼容参考）
├── bpe.cj           # 纯仓颉 BPE 分词器（训练/编码/解码/词表持久化）
├── main.cj          # 训练循环、生成、命令行参数
├── gradcheck.cj     # 纯仓颉有限差分梯度数值检验
├── data.txt         # 训练语料（TinyStories 风格，216KB）
├── bpe_merges.txt   # 训练好的 256 条 BPE 合并规则
├── params.txt       # 训练好的模型参数（每行一个 Float64）
├── params_v1_bytelevel.txt  # 旧版字节级模型权重备份（v1，32448 参数）
├── train_log.txt    # v1 训练日志
├── test_e2e.py      # 端到端测试（编译→梯度检验→训练→保存→加载→生成）
├── docs/            # 训练流程图（整体流程 + 单步迭代）
│   ├── training-flow.svg
│   └── step-flow.svg
└── zi_lm.exe        # 编译产物
```

## 编译与运行

```bash
cd ZiLM

# 主程序（裸编译，零警告零错误）
cjc tensor.cj model.cj data.cj bpe.cj main.cj -o zi_lm.exe

# 梯度数值检验程序
cjc tensor.cj model.cj data.cj gradcheck.cj -o gradcheck.exe
./gradcheck.exe                 # 应输出 [PASS]

# 训练（默认 1200 步）
./zi_lm.exe
./zi_lm.exe --steps 2000 --lr 0.005

# 加载已训练参数并生成
./zi_lm.exe --generate

# 强制从语料重新训练 BPE 词表
./zi_lm.exe --train-bpe --steps 100

# 端到端测试（Python 仅作测试编排，模型仍是纯仓颉）
python test_e2e.py
python test_e2e.py --steps 200
```

## 关键实现说明

- **BPE 分词**：`IntMap` 开放寻址哈希表统计相邻字节对频次，每次合并最高频对并重写序列，直到词表 512；编码时按规则学习顺序（rank）从左到右应用合并。解码递归展开 token 至字节序列，过滤非 ASCII 字节以保证生成阶段不抛 UTF-8 异常。
- **RoPE**：对每个位置 `t`、维度对 `(2i, 2i+1)` 施加角度 `t * 10000^(-2i/D)` 的二维旋转；反向传播利用旋转矩阵正交性，直接以 `-angle` 逆旋转还原梯度。
- **SwiGLU 反向**：`silu'(x) = sigmoid(x) * (1 + x * (1 - sigmoid(x)))`，两路梯度分别经 `W1` 与 `W3` 回传后相加。
- **权重绑定**：`E` 同时承担嵌入查表与输出投影，梯度在 `g.dE` 累加两路贡献：`dlogits^T @ af`（输出投影）与 `dx`（查表，含残差直连路径）。
- **梯度数值检验**：`gradcheck.cj` 用中心差分 `(L(θ+ε) - L(θ-ε)) / 2ε` 对 13 组参数各抽样 10 个元素比对，最大相对误差约 `1e-6`，阈值 `1e-4`。它曾定位并修复两处真实 bug：权重绑定梯度的转置错误、以及残差直连路径梯度漏加（旧版 v1 亦存在该隐患）。

## 实测结果（v2 正式训练）

- 训练：1200 步，batch=8，base lr=5e-3，CPU 耗时约 38 分钟；loss **6.273 → 0.684**
- 生成样例（加载 `params.txt`）：

> While walking in the park, Sam saw a soft teddy bear in the forest. One day, Mia found a soft teddy bear in the park. Ben was so excited! His mom smiled and said, "You can take it home, Jack!" The sun went down and the stars came out.

- 端到端测试：`python test_e2e.py --steps 100` → **18/18 通过**（裸编译零警告、13 组梯度检验、BPE 压缩 3.43x、loss 下降、参数保存/加载/生成均正常，自动恢复正式权重）

## 与 v1 的对比

| 项目 | v1（字节级） | v2（ZiLM） |
|------|------------|-----------|
| 分词 | 字节级，词表 58 | BPE，词表 512，压缩 3.43x |
| 位置编码 | 可学习 P 矩阵 | RoPE |
| FFN | ReLU（2 矩阵） | SwiGLU（3 矩阵） |
| 输出投影 | 独立 Wout | 与 E 权重绑定 |
| 参数量 | 32,448 | 50,368 |
| 梯度校验 | 无 | 13 组参数有限差分检验通过 |
