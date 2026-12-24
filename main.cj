// main.cj —— 仓颉版 ZiLM：BPE + RoPE + SwiGLU + 权重绑定，训练 + 生成
// 用法：
//   cjc tensor.cj model.cj data.cj bpe.cj main.cj -o zi_lm.exe
//   ./zi_lm.exe                     # 训练 1500 步并生成样例
//   ./zi_lm.exe --steps 3000        # 指定步数
//   ./zi_lm.exe --generate          # 只加载已保存参数并生成
//   ./zi_lm.exe --threads 8          # 8 路并发训练（data parallelism）
//   ./zi_lm.exe --train-bpe         # 强制从语料重新训练 BPE 词表
import std.math.*
import std.random.*
import std.fs.*
import std.convert.*
import std.collection.*

let DATA_FILE = "data.txt"
let BPE_FILE = "bpe_merges.txt"
let BPE_VOCAB: Int64 = 512

// 训练配置
var STEPS: Int64 = 1200
var BATCH: Int64 = 8
var THREADS: Int64 = 1       // 同时执行前向/反向的并发任务数（1 = 串行）
var LEARN_RATE: Float32 = 5e-3
var SEED: Int64 = -1         // >=0 时固定随机种子，保证实验可复现
var PARAM_FILE: String = "params.txt"   // 权重文件路径，便于基准测试隔离
var GEN_ONLY = false
var TRAIN_BPE = false
var SHOW_HELP = false

// 解析命令行参数
func parseArgs(args: Array<String>): Unit {
    var i = 0
    while (i < args.size) {
        if (args[i] == "--steps" && i + 1 < args.size) {
            STEPS = Int64.parse(args[i + 1])
            i += 1
        } else if (args[i] == "--batch-size" && i + 1 < args.size) {
            BATCH = Int64.parse(args[i + 1])
            i += 1
        } else if (args[i] == "--threads" && i + 1 < args.size) {
            THREADS = Int64.parse(args[i + 1])
            i += 1
        } else if (args[i] == "--seed" && i + 1 < args.size) {
            SEED = Int64.parse(args[i + 1])
            i += 1
        } else if (args[i] == "--param-file" && i + 1 < args.size) {
            PARAM_FILE = args[i + 1]
            i += 1
        } else if (args[i] == "--lr" && i + 1 < args.size) {
            LEARN_RATE = Float32.parse(args[i + 1])
            i += 1
        } else if (args[i] == "--generate") {
            GEN_ONLY = true
        } else if (args[i] == "--train-bpe") {
            TRAIN_BPE = true
        } else if (args[i] == "--help") {
            SHOW_HELP = true
            println("用法: zi_lm [--steps N] [--batch-size N] [--threads N] [--lr X] [--seed N] [--param-file PATH] [--generate] [--train-bpe]")
        }
        i += 1
    }
}

// 检测文件是否存在且可读
func hasFile(path: String): Bool {
    try {
        return File.readFrom(Path(path)).size > 0
    } catch (e: Exception) {
        return false
    }
}

// 学习率调度：线性 warmup + 余弦衰减
func lrAt(step: Int64, total: Int64, base: Float32): Float32 {
    let warmup = 50
    if (step < warmup) { return base * Float32(step + 1) / Float32(warmup) }
    if (step >= total) { return base * 0.1 }
    let ratio = Float64(step - warmup) / Float64(total - warmup)
    let cosine = 0.5 * (1.0 + cos(3.14159265358979 * ratio))
    return base * 0.1 + (base - base * 0.1) * Float32(cosine)
}

// 从 token 序列中采样一个 batch 的输入和目标（写入预分配缓冲区）
func sampleBatchInto(data: Array<Int64>, rng: Random,
                     inputs: Array<Int64>, targets: Array<Int64>): Unit {
    let maxStart = data.size - T - 1
    let start = Int64(rng.nextUInt64() % UInt64(maxStart))
    for (t in 0..T) {
        inputs[t] = data[start + t]
        targets[t] = data[start + t + 1]
    }
}

// 生成文本：给定起始 prompt 的 token id，自回归生成 n 个 token
func generate(p: Params, promptIds: Array<Int64>, n: Int64,
              temperature: Float32, rng: Random): Array<Int64> {
    let ctx = Array<Int64>(T, repeat: 0)
    var promptLen = promptIds.size
    if (promptLen > T) { promptLen = T }
    for (i in 0..promptLen) { ctx[i] = promptIds[promptIds.size - promptLen + i] }
    let fill = if (promptLen > 0) { promptIds[promptIds.size - promptLen] } else { 0 }
    for (i in promptLen..T) { ctx[i] = fill }

    // 生成一个独立 Workspace，避免每次采样重复分配
    let ws = Workspace(p.E.rows)
    let probs = Array<Float32>(p.E.rows, repeat: 0.0)
    let out = ArrayList<Int64>()
    for (_ in 0..n) {
        let (logits, _) = forwardInto(p, ctx, ws)
        let last = T - 1
        var maxv = logits.get(last, 0)
        for (v in 1..p.E.rows) { if (logits.get(last, v) > maxv) { maxv = logits.get(last, v) } }
        var sum: Float32 = 0.0
        for (v in 0..p.E.rows) {
            let e = exp((logits.get(last, v) - maxv) / temperature)
            probs[v] = e
            sum += e
        }
        let r = Float32(rng.nextFloat64()) * sum
        var acc: Float32 = 0.0
        var next = 0
        for (v in 0..p.E.rows) {
            acc += probs[v]
            if (acc >= r) { next = v; break }
        }
        out.add(next)
        for (t in 0..(T - 1)) { ctx[t] = ctx[t + 1] }
        ctx[T - 1] = next
    }
    return out.toArray()
}

// 保存参数到文本文件（每行一个 Float64）
func saveParams(p: Params, path: String): Unit {
    let sb = StringBuilder()
    let mats = [p.E, p.Wq, p.Wk, p.Wv, p.W1, p.b1, p.W3, p.b3, p.W2, p.b2,
                p.ln1, p.ln2, p.lnf]
    for (m in mats) {
        for (v in m.data) {
            // 经 Float64 输出完整有效数字，保证 Float32 权重精确往返
            sb.append("${Float64(v)}\n")
        }
    }
    File.writeTo(Path(path), sb.toString().toArray())
}

// 从文本文件加载参数
func loadParams(p: Params, path: String): Unit {
    let text = readTextFile(path)
    // 注意：逐字节遍历时 UInt8.toString() 返回字节数值而非字符，必须用 split。
    let lines = text.split('\n')
    var list = ArrayList<Float32>()
    for (line in lines) {
        if (line.size > 0) { list.add(Float32.parse(line)) }
    }
    let vals = list.toArray()
    let mats = [p.E, p.Wq, p.Wk, p.Wv, p.W1, p.b1, p.W3, p.b3, p.W2, p.b2,
                p.ln1, p.ln2, p.lnf]
    var idx = 0
    for (m in mats) {
        for (i in 0..m.data.size) {
            if (idx < vals.size) { m.data[i] = vals[idx]; idx += 1 }
        }
    }
}

// 单个样本的前向 + 反向，使用独占 Workspace / Grad，只读共享 p，零临时分配
func trainOne(p: Params, ws: Workspace, gs: Grad,
              inputs: Array<Int64>, targets: Array<Int64>): Float32 {
    let (_, cache) = forwardInto(p, inputs, ws)
    return backwardInto(p, gs, inputs, targets, cache, ws)
}

// 取出 Grad 的全部底层数组（Array 为引用类型，可直接原地累加）
func gradArrays(g: Grad): Array<Array<Float32>> {
    return [g.dE.data, g.dWq.data, g.dWk.data, g.dWv.data,
            g.dW1.data, g.db1.data, g.dW3.data, g.db3.data,
            g.dW2.data, g.db2.data, g.dln1.data, g.dln2.data, g.dlnf.data]
}

// dst += src，逐元素累加
func addGrad(dst: Grad, src: Grad): Unit {
    let a = gradArrays(dst)
    let b = gradArrays(src)
    for (k in 0..a.size) {
        let da = a[k]
        let sb = b[k]
        for (i in 0..da.size) { da[i] += sb[i] }
    }
}

main(args: Array<String>) {
    parseArgs(args)
    if (SHOW_HELP) { return 0 }
    let rng = if (SEED >= 0) { Random(UInt64(SEED)) } else { Random() }

    // 1. 读取语料，构建/加载 BPE 分词器
    let text = readTextFile(DATA_FILE)
    let bpe = BPE()
    if (TRAIN_BPE || !hasFile(BPE_FILE)) {
        bpe.train(text, BPE_VOCAB)
        bpe.save(BPE_FILE)
        println("BPE 规则已保存: ${BPE_FILE}")
    } else {
        bpe.load(BPE_FILE)
        println("已加载 BPE 规则: ${BPE_FILE} | 词表: ${bpe.vocabSize}")
    }
    let data = bpe.encode(text)
    println("语料: ${text.size} 字节 -> ${data.size} BPE tokens | 压缩率 ${Float64(text.size) / Float64(data.size)}x")

    // 2. 初始化参数
    let p = Params(bpe.vocabSize, rng)
    println("模型参数量: ${p.count()} | 架构: 单层 Transformer D=${D} T=${T} RoPE + SwiGLU + 权重绑定")

    if (GEN_ONLY) {
        loadParams(p, PARAM_FILE)
        println("已加载参数: ${PARAM_FILE}")
        let prompt = "Once upon a time"
        let ids = generate(p, bpe.encode(prompt), 100, 0.8, rng)
        println("=== 生成样例 ===")
        println(bpe.decode(ids))
        return 0
    }

    // 3. 训练
    let g = Grad(p)
    let opt = AdamState(p)
    // 并发上限：Workspace 预分配后训练期零临时 Mat 分配，16 路并发不再 OOM
    let MAX_THREADS: Int64 = 16
    var nWorkers = if (THREADS < 1) { 1 } else { THREADS }
    if (nWorkers > MAX_THREADS) {
        println("注意: --threads ${nWorkers} 超过上限 ${MAX_THREADS}，已自动限制为 ${MAX_THREADS}")
        nWorkers = MAX_THREADS
    }
    // 预分配每线程独占的 Workspace 与 Grad，以及 batch 样本缓冲（训练期零临时分配）
    let wsList = ArrayList<Workspace>()
    let gradList = ArrayList<Grad>()
    for (_ in 0..nWorkers) { wsList.add(Workspace(p.E.rows)); gradList.add(Grad(p)) }
    let workspaces = wsList.toArray()
    let workerGrads = gradList.toArray()
    let inList = ArrayList<Array<Int64>>()
    let tgList = ArrayList<Array<Int64>>()
    for (_ in 0..BATCH) {
        inList.add(Array<Int64>(T, repeat: 0))
        tgList.add(Array<Int64>(T, repeat: 0))
    }
    let batchIn = inList.toArray()
    let batchTg = tgList.toArray()

    println("开始训练: ${STEPS} 步, batch=${BATCH}, threads=${nWorkers}, lr=${LEARN_RATE} | Float32 + Workspace 复用")
    var lossSum: Float32 = 0.0
    var lossCnt: Int64 = 0
    for (step in 0..STEPS) {
        g.zero()
        // 主线程按序预采样 batch：保证并发与串行使用完全相同的样本序列
        for (b in 0..BATCH) { sampleBatchInto(data, rng, batchIn[b], batchTg[b]) }

        // 分波并发：每波最多 nWorkers 个独立样本任务，Params 只读共享、无锁
        var submitted = 0
        while (submitted < BATCH) {
            let wave = if (BATCH - submitted < nWorkers) { BATCH - submitted } else { nWorkers }
            let futs = ArrayList<Future<Float32>>()
            for (w in 0..wave) {
                workerGrads[w].zero()
                let ws = workspaces[w]
                let gs = workerGrads[w]
                let inputs = batchIn[submitted + w]
                let targets = batchTg[submitted + w]
                futs.add(spawn { trainOne(p, ws, gs, inputs, targets) })
            }
            // 按样本顺序收集累加，保证与串行版浮点累加顺序逐位一致
            var collected = 0
            for (f in futs) {
                let loss = f.get()
                addGrad(g, workerGrads[collected])
                lossSum += loss
                lossCnt += 1
                collected += 1
            }
            submitted += wave
        }
        let invB: Float32 = 1.0 / Float32(BATCH)
        scaleGrad(g, invB)
        let lr = lrAt(step, STEPS, LEARN_RATE)
        adamStep(p, g, opt, lr, 0.9, 0.99, 1e-8, 0.01, step + 1)

        if ((step + 1) % 100 == 0 || step == 0) {
            println("step ${step + 1}/${STEPS}  loss ${lossSum / Float32(lossCnt)}  lr ${lr}")
            lossSum = 0.0
            lossCnt = 0
        }
        if ((step + 1) % 400 == 0) {
            let ids = generate(p, bpe.encode("Once upon a time"), 60, 0.8, rng)
            println("--- 样例 @ ${step + 1} ---")
            println(bpe.decode(ids))
        }
    }

    // 4. 保存参数
    saveParams(p, PARAM_FILE)
    println("参数已保存: ${PARAM_FILE}")
    let ids = generate(p, bpe.encode("Once upon a time"), 100, 0.8, rng)
    println("=== 最终生成样例 ===")
    println(bpe.decode(ids))
    return 0
}

// 梯度整体缩放
func scaleGrad(g: Grad, s: Float32): Unit {
    let mats = [g.dE, g.dWq, g.dWk, g.dWv, g.dW1, g.db1, g.dW3, g.db3,
                g.dW2, g.db2, g.dln1, g.dln2, g.dlnf]
    for (m in mats) { m.scaleInPlace(s) }
}
