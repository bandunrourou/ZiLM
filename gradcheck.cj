// gradcheck.cj —— 纯仓颉有限差分梯度数值检验（Float32）
// 逐参数组对比解析梯度（backwardInto）与中心差分数值梯度（lossOnlyInto）：
//   numerical = (loss(theta + eps) - loss(theta - eps)) / (2 * eps)
//   pass iff  |analytic - numerical| <= atol + rtol * max(|analytic|, |numerical|)
// Float32 中心差分存在 ~1e-5 的舍入噪声，小梯度处需采用绝对+相对混合容差。
// 编译：cjc tensor.cj model.cj data.cj gradcheck.cj -o gradcheck.exe
// 运行：./gradcheck.exe
import std.math.*
import std.random.*

func checkMat(name: String, param: Mat, grad: Mat, p: Params, ws: Workspace,
              tokens: Array<Int64>, targets: Array<Int64>,
              eps: Float32, atol: Float32, rtol: Float32,
              samples: Int64): (Float32, Float32, Int64) {
    let n = param.data.size
    var stride = n / samples
    if (stride < 1) { stride = 1 }
    var maxRel: Float32 = 0.0
    var maxAbs: Float32 = 0.0
    var fails: Int64 = 0
    var checked: Int64 = 0
    var i: Int64 = 0
    while (i < n && checked < samples) {
        let orig = param.data[i]
        param.data[i] = orig + eps
        let lp = lossOnlyInto(p, tokens, targets, ws)
        param.data[i] = orig - eps
        let lm = lossOnlyInto(p, tokens, targets, ws)
        param.data[i] = orig
        let num = (lp - lm) / (2.0 * eps)
        let ana = grad.data[i]
        let diff = abs(ana - num)
        let scale = max(abs(ana), abs(num))
        let denom = max(scale, Float32(1e-6))
        if (diff > maxAbs) { maxAbs = diff }
        if (diff / denom > maxRel) { maxRel = diff / denom }
        if (diff > atol + rtol * scale) { fails += 1 }
        checked += 1
        i += stride
    }
    println("  ${name}: 抽样 ${checked}/${n}, 最大绝对误差=${maxAbs}, 最大相对误差=${maxRel}, 失败=${fails}")
    return (maxRel, maxAbs, fails)
}

main(): Int64 {
    let eps: Float32 = 1e-2
    let atol: Float32 = 5e-5
    let rtol: Float32 = 2e-2
    let samplesPerGroup: Int64 = 10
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
    let ws = Workspace(V)
    let (_, cache) = forwardInto(p, tokens, ws)
    let loss = backwardInto(p, g, tokens, targets, cache, ws)

    // 校验 lossOnly 与 backward 返回值一致
    let loss2 = lossOnlyInto(p, tokens, targets, ws)
    let lossDiff = abs(loss - loss2)
    println("=" * 72)
    println("纯仓颉梯度数值检验（Float32 中心差分 eps=${eps}, atol=${atol}, rtol=${rtol}）")
    println("架构: D=${D} T=${T} HIDDEN=${HIDDEN} V=${V} RoPE + SwiGLU + 权重绑定")
    println("参数量: ${p.count()} | loss(backward)=${loss} | loss(lossOnly)=${loss2} | 差值=${lossDiff}")
    println("=" * 72)

    var worstRel: Float32 = 0.0
    var worstAbs: Float32 = 0.0
    var totalFails: Int64 = 0
    let results = [
        checkMat("E (嵌入+输出绑定)", p.E, g.dE, p, ws, tokens, targets, eps, atol, rtol, samplesPerGroup),
        checkMat("Wq", p.Wq, g.dWq, p, ws, tokens, targets, eps, atol, rtol, samplesPerGroup),
        checkMat("Wk", p.Wk, g.dWk, p, ws, tokens, targets, eps, atol, rtol, samplesPerGroup),
        checkMat("Wv", p.Wv, g.dWv, p, ws, tokens, targets, eps, atol, rtol, samplesPerGroup),
        checkMat("W1 (SwiGLU 线性)", p.W1, g.dW1, p, ws, tokens, targets, eps, atol, rtol, samplesPerGroup),
        checkMat("b1", p.b1, g.db1, p, ws, tokens, targets, eps, atol, rtol, samplesPerGroup),
        checkMat("W3 (SwiGLU 门控)", p.W3, g.dW3, p, ws, tokens, targets, eps, atol, rtol, samplesPerGroup),
        checkMat("b3", p.b3, g.db3, p, ws, tokens, targets, eps, atol, rtol, samplesPerGroup),
        checkMat("W2", p.W2, g.dW2, p, ws, tokens, targets, eps, atol, rtol, samplesPerGroup),
        checkMat("b2", p.b2, g.db2, p, ws, tokens, targets, eps, atol, rtol, samplesPerGroup),
        checkMat("ln1", p.ln1, g.dln1, p, ws, tokens, targets, eps, atol, rtol, samplesPerGroup),
        checkMat("ln2", p.ln2, g.dln2, p, ws, tokens, targets, eps, atol, rtol, samplesPerGroup),
        checkMat("lnf", p.lnf, g.dlnf, p, ws, tokens, targets, eps, atol, rtol, samplesPerGroup)
    ]
    for (r in results) {
        worstRel = max(worstRel, r[0])
        worstAbs = max(worstAbs, r[1])
        totalFails += r[2]
    }

    println("=" * 72)
    println("13 组参数共抽样 ${13 * samplesPerGroup} 点 | 最大绝对误差=${worstAbs} | 最大相对误差=${worstRel} | 失败=${totalFails}")
    let ok = totalFails == 0 && lossDiff < Float32(1e-5)
    if (ok) {
        println("[PASS] 手写反向传播与数值梯度一致（含 RoPE / SwiGLU / 权重绑定）")
        return 0
    } else {
        println("[FAIL] 梯度不一致，请检查反向传播实现")
        return 1
    }
}
