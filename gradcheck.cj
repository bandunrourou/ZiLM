// gradcheck.cj —— 纯仓颉有限差分梯度数值检验
// 逐参数组对比解析梯度（backward）与中心差分数值梯度（lossOnly）：
//   numerical = (loss(theta + eps) - loss(theta - eps)) / (2 * eps)
//   relative  = |analytic - numerical| / max(|analytic|, |numerical|, 1e-6)
// 编译：cjc tensor.cj model.cj data.cj gradcheck.cj -o gradcheck.exe
// 运行：./gradcheck.exe
import std.math.*
import std.random.*

// 对单个参数矩阵抽样若干元素做中心差分校验，返回最大相对误差
func checkMat(name: String, param: Mat, grad: Mat, p: Params,
              tokens: Array<Int64>, targets: Array<Int64>,
              eps: Float64, samples: Int64): Float64 {
    let n = param.data.size
    var stride = n / samples
    if (stride < 1) { stride = 1 }
    var maxRel = 0.0
    var checked: Int64 = 0
    var i: Int64 = 0
    while (i < n && checked < samples) {
        let orig = param.data[i]
        param.data[i] = orig + eps
        let lp = lossOnly(p, tokens, targets)
        param.data[i] = orig - eps
        let lm = lossOnly(p, tokens, targets)
        param.data[i] = orig
        let num = (lp - lm) / (2.0 * eps)
        let ana = grad.data[i]
        let denom = max(abs(ana), abs(num), 1e-6)
        let rel = abs(ana - num) / denom
        if (rel > maxRel) { maxRel = rel }
        checked += 1
        i += stride
    }
    println("  ${name}: 抽样 ${checked}/${n} 参数, 最大相对误差 = ${maxRel}")
    return maxRel
}

main(): Int64 {
    let eps = 1e-5
    let samplesPerGroup: Int64 = 10
    let threshold = 1e-4
    let rng = Random()
    let V: Int64 = 12

    // 构造确定性输入与目标（覆盖所有 24 个位置）
    let tokens = Array<Int64>(T, repeat: 0)
    let targets = Array<Int64>(T, repeat: 0)
    for (t in 0..T) {
        tokens[t] = Int64((t * 5 + 1) % V)
        targets[t] = Int64((t * 7 + 3) % V)
    }

    let p = Params(V, rng)
    let g = Grad(p)
    let (_, cache) = forward(p, tokens)
    let loss = backward(p, g, tokens, targets, cache)

    // 校验 lossOnly 与 backward 返回值一致
    let loss2 = lossOnly(p, tokens, targets)
    let lossDiff = abs(loss - loss2)
    println("=" * 64)
    println("纯仓颉梯度数值检验（中心差分 eps=${eps}）")
    println("架构: D=${D} T=${T} HIDDEN=${HIDDEN} V=${V} RoPE + SwiGLU + 权重绑定")
    println("参数量: ${p.count()} | loss(backward)=${loss} | loss(lossOnly)=${loss2} | 差值=${lossDiff}")
    println("=" * 64)

    var worst = 0.0
    worst = max(worst, checkMat("E (嵌入+输出绑定)", p.E, g.dE, p, tokens, targets, eps, samplesPerGroup))
    worst = max(worst, checkMat("Wq", p.Wq, g.dWq, p, tokens, targets, eps, samplesPerGroup))
    worst = max(worst, checkMat("Wk", p.Wk, g.dWk, p, tokens, targets, eps, samplesPerGroup))
    worst = max(worst, checkMat("Wv", p.Wv, g.dWv, p, tokens, targets, eps, samplesPerGroup))
    worst = max(worst, checkMat("W1 (SwiGLU 线性)", p.W1, g.dW1, p, tokens, targets, eps, samplesPerGroup))
    worst = max(worst, checkMat("b1", p.b1, g.db1, p, tokens, targets, eps, samplesPerGroup))
    worst = max(worst, checkMat("W3 (SwiGLU 门控)", p.W3, g.dW3, p, tokens, targets, eps, samplesPerGroup))
    worst = max(worst, checkMat("b3", p.b3, g.db3, p, tokens, targets, eps, samplesPerGroup))
    worst = max(worst, checkMat("W2", p.W2, g.dW2, p, tokens, targets, eps, samplesPerGroup))
    worst = max(worst, checkMat("b2", p.b2, g.db2, p, tokens, targets, eps, samplesPerGroup))
    worst = max(worst, checkMat("ln1", p.ln1, g.dln1, p, tokens, targets, eps, samplesPerGroup))
    worst = max(worst, checkMat("ln2", p.ln2, g.dln2, p, tokens, targets, eps, samplesPerGroup))
    worst = max(worst, checkMat("lnf", p.lnf, g.dlnf, p, tokens, targets, eps, samplesPerGroup))

    println("=" * 64)
    println("全部参数组最大相对误差 = ${worst} | 阈值 = ${threshold}")
    let ok = worst < threshold && lossDiff < 1e-9
    if (ok) {
        println("[PASS] 手写反向传播与数值梯度一致（含 RoPE / SwiGLU / 权重绑定）")
        return 0
    } else {
        println("[FAIL] 梯度不一致，请检查反向传播实现")
        return 1
    }
}
