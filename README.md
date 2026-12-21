# 仓颉版最小大语言模型（Mini LLM in Cangjie）

用**仓颉编程语言（Cangjie）**从零实现的最小 decoder-only Transformer，**不依赖任何深度学习框架**——张量运算、反向传播、AdamW 优化器全部手写，利用CPU进行训练。
仓颉版用更小的规模换取**仓库零外部依赖、编译即得可执行文件**，适合理解 LLM 底层数学原理。

## 环境

- 仓颉编译器：`cjc` 1.0.6（cjnative），已装于 `D:\Program\Cangjie`
- 无需第三方库，仅用标准库 `std.math` / `std.random` / `std.fs` / `std.collection` / `std.convert`

## 模型架构

| 组件 | 实现 |
|------|------|
| 分词 | 字节级（ASCII 语料等价字符级），词表 58 |
| 嵌入 | Token Embedding + 可学习位置编码 |
| 注意力 | 单头因果自注意力（带 causal mask） |
| 归一化 | RMSNorm（手写前向+反向） |
| 前馈网络 | Linear → ReLU → Linear（4 倍隐藏维度） |
| 输出 | 线性投影到词表 + softmax |
| 优化 | 手写反向传播 + AdamW + warmup/余弦衰减 |
| 生成 | 温度采样自回归生成 |

**规模**：单层 Transformer，D=48，上下文 T=24，约 **3.2 万参数**。

## 文件结构

```
mini-llm-cj/
├── tensor.cj        # 张量运算库（矩阵乘法/转置/softmax/RMSNorm/ReLU 等）
├── model.cj         # 模型定义、前向、反向传播、AdamW
├── data.cj          # 字节级分词器 + 语料读取
├── main.cj          # 训练循环、生成、命令行参数
├── data.txt         # 训练语料（TinyStories 风格）
├── params.txt       # 训练好的模型参数（每行一个浮点数）
├── train_log.txt    # 训练日志
├── test_e2e.py      # 端到端测试（训练→保存→加载→生成）
└── mini_llm.exe     # 编译产物
```

## 编译与运行

```bash
cd mini-llm-cj

# 编译（无警告、无错误）
cjc tensor.cj model.cj data.cj main.cj -o mini_llm.exe

# 训练（默认 1500 步）
mini_llm.exe

# 指定步数
mini_llm.exe --steps 3000

# 调整学习率
mini_llm.exe --steps 1000 --lr 0.002

# 加载已训练参数并生成
mini_llm.exe --generate
```

## 训练效果

loss 随训练稳定下降（实测）：

| 步数 | loss |
|------|------|
| 1 | 4.10 |
| 100 | 2.99 |
| 200 | 2.17 |
| 300 | 1.86 |
| 1200 | 见 train_log.txt |

随着训练，模型逐渐学会英语拼写、常见词和 TinyStories 的句式套路，能生成语法基本通顺的儿童故事片段。


## 关键实现说明

- **反向传播**：手写 softmax、RMSNorm、ReLU、矩阵乘的梯度，逐层回传并累加到各参数梯度。
- **RMSNorm 梯度**：包含两条路径（对 weight 的梯度 + 对输入的归一化梯度及均值项修正）。
- **因果 mask**：注意力分数上三角置 `-1e9`，softmax 后近似为 0，保证自回归性质。
- **参数持久化**：简单的文本文件，每行一个 Float64，按固定顺序保存/加载。
