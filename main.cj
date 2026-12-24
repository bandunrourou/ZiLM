// main.cj —— 仓颉版 ZiLM：BPE + RoPE + SwiGLU + 权重绑定，训练 + 生成
// 用法：
//   cjc tensor.cj model.cj data.cj bpe.cj main.cj -o zi_lm.exe
//   ./zi_lm.exe                     # 训练 1500 步并生成样例
//   ./zi_lm.exe --steps 3000        # 指定步数
//   ./zi_lm.exe --generate          # 只加载已保存参数并生成
//   ./zi_lm.exe --train-bpe         # 强制从语料重新训练 BPE 词表
import std.math.*
import std.random.*
import std.fs.*
import std.convert.*
import std.collection.*

let DATA_FILE = "data.txt"
let PARAM_FILE = "params.txt"
let BPE_FILE = "bpe_merges.txt"
let BPE_VOCAB: Int64 = 512

// 训练配置
var STEPS: Int64 = 1200
var BATCH: Int64 = 8
var LEARN_RATE: Float64 = 5e-3
var GEN_ONLY = false
var TRAIN_BPE = false

// 解析命令行参数
func parseArgs(args: Array<String>): Unit {
    var i = 0
    while (i < args.size) {
        if (args[i] == "--steps" && i + 1 < args.size) {
            STEPS = Int64.parse(args[i + 1])
            i += 1
        } else if (args[i] == "--lr" && i + 1 < args.size) {
            LEARN_RATE = Float64.parse(args[i + 1])
            i += 1
        } else if (args[i] == "--generate") {
            GEN_ONLY = true
        } else if (args[i] == "--train-bpe") {
            TRAIN_BPE = true
        } else if (args[i] == "--help") {
            println("用法: zi_lm [--steps N] [--lr X] [--generate] [--train-bpe]")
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
func lrAt(step: Int64, total: Int64, base: Float64): Float64 {
    let warmup = 50
    if (step < warmup) { return base * Float64(step + 1) / Float64(warmup) }
    if (step >= total) { return base * 0.1 }
    let ratio = Float64(step - warmup) / Float64(total - warmup)
    return base * 0.1 + 0.5 * (base - base * 0.1) * (1.0 + cos(3.14159265358979 * ratio))
}

// 从 token 序列中采样一个 batch 的输入和目标
func sampleBatch(data: Array<Int64>, rng: Random): (Array<Int64>, Array<Int64>) {
    let maxStart = data.size - T - 1
    let start = Int64(rng.nextUInt64() % UInt64(maxStart))
    let inputs = Array<Int64>(T, repeat: 0)
    let targets = Array<Int64>(T, repeat: 0)
    for (t in 0..T) {
        inputs[t] = data[start + t]
        targets[t] = data[start + t + 1]
    }
    return (inputs, targets)
}

// 生成文本：给定起始 prompt 的 token id，自回归生成 n 个 token
func generate(p: Params, promptIds: Array<Int64>, n: Int64,
              temperature: Float64, rng: Random): Array<Int64> {
    let ctx = Array<Int64>(T, repeat: 0)
    var promptLen = promptIds.size
    if (promptLen > T) { promptLen = T }
    for (i in 0..promptLen) { ctx[i] = promptIds[promptIds.size - promptLen + i] }
    let fill = if (promptLen > 0) { promptIds[promptIds.size - promptLen] } else { 0 }
    for (i in promptLen..T) { ctx[i] = fill }

    let out = ArrayList<Int64>()
    for (_ in 0..n) {
        let (logits, _) = forward(p, ctx)
        let last = T - 1
        let probs = Array<Float64>(p.E.rows, repeat: 0.0)
        var maxv = logits.get(last, 0)
        for (v in 1..p.E.rows) { if (logits.get(last, v) > maxv) { maxv = logits.get(last, v) } }
        var sum = 0.0
        for (v in 0..p.E.rows) {
            let e = exp((logits.get(last, v) - maxv) / temperature)
            probs[v] = e
            sum += e
        }
        let r = rng.nextFloat64() * sum
        var acc = 0.0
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
            sb.append("${v}\n")
        }
    }
    File.writeTo(Path(path), sb.toString().toArray())
}

// 从文本文件加载参数
func loadParams(p: Params, path: String): Unit {
    let text = readTextFile(path)
    // 注意：逐字节遍历时 UInt8.toString() 返回字节数值而非字符，必须用 split。
    let lines = text.split('\n')
    var list = ArrayList<Float64>()
    for (line in lines) {
        if (line.size > 0) { list.add(Float64.parse(line)) }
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

main(args: Array<String>) {
    parseArgs(args)
    let rng = Random()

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
    println("开始训练: ${STEPS} 步, batch=${BATCH}, lr=${LEARN_RATE}")
    var lossSum = 0.0
    var lossCnt = 0
    for (step in 0..STEPS) {
        g.zero()
        for (_ in 0..BATCH) {
            let (inputs, targets) = sampleBatch(data, rng)
            let (_, cache) = forward(p, inputs)
            let loss = backward(p, g, inputs, targets, cache)
            lossSum += loss
            lossCnt += 1
        }
        let invB = 1.0 / Float64(BATCH)
        scaleGrad(g, invB)
        let lr = lrAt(step, STEPS, LEARN_RATE)
        adamStep(p, g, opt, lr, 0.9, 0.99, 1e-8, 0.01, step + 1)

        if ((step + 1) % 100 == 0 || step == 0) {
            println("step ${step + 1}/${STEPS}  loss ${lossSum / Float64(lossCnt)}  lr ${lr}")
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
func scaleGrad(g: Grad, s: Float64): Unit {
    let mats = [g.dE, g.dWq, g.dWk, g.dWv, g.dW1, g.db1, g.dW3, g.db3,
                g.dW2, g.db2, g.dln1, g.dln2, g.dlnf]
    for (m in mats) { m.scaleInPlace(s) }
}
