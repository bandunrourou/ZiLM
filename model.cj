// model.cj —— 单层 decoder-only Transformer，手写前向 + 反向传播
// 架构：TokenEmbedding + PositionalEmbedding -> [RMSNorm -> 因果自注意力 -> 残差
//       -> RMSNorm -> FFN -> 残差] -> RMSNorm -> 输出投影 -> softmax
import std.math.*
import std.random.*

// 超参数常量
let D: Int64 = 48          // 嵌入维度
let T: Int64 = 24          // 上下文长度
let HIDDEN: Int64 = 4 * D  // FFN 隐藏维度

// 模型全部参数
struct Params {
    var E: Mat     // 词表嵌入 (V, D)
    var P: Mat     // 位置嵌入 (T, D)
    var Wq: Mat    // (D, D)
    var Wk: Mat
    var Wv: Mat
    var W1: Mat    // (D, HIDDEN)
    var b1: Mat    // (1, HIDDEN)
    var W2: Mat    // (HIDDEN, D)
    var b2: Mat    // (1, D)
    var Wout: Mat  // (D, V)
    var ln1: Mat   // (1, D)
    var ln2: Mat   // (1, D)
    var lnf: Mat   // (1, D)

    init(V: Int64, rng: Random) {
        let s = 0.08
        this.E = Mat.randn(V, D, rng, s)
        this.P = Mat.randn(T, D, rng, s)
        this.Wq = Mat.randn(D, D, rng, s)
        this.Wk = Mat.randn(D, D, rng, s)
        this.Wv = Mat.randn(D, D, rng, s)
        this.W1 = Mat.randn(D, HIDDEN, rng, s)
        this.b1 = Mat.zeros(1, HIDDEN)
        this.W2 = Mat.randn(HIDDEN, D, rng, s)
        this.b2 = Mat.zeros(1, D)
        this.Wout = Mat.randn(D, V, rng, s)
        this.ln1 = Mat(1, D, Array<Float64>(D, repeat: 1.0))
        this.ln2 = Mat(1, D, Array<Float64>(D, repeat: 1.0))
        this.lnf = Mat(1, D, Array<Float64>(D, repeat: 1.0))
    }

    // 参数个数
    func count(): Int64 {
        var n: Int64 = 0
        n += this.E.rows * this.E.cols
        n += this.P.rows * this.P.cols
        n += this.Wq.rows * this.Wq.cols
        n += this.Wk.rows * this.Wk.cols
        n += this.Wv.rows * this.Wv.cols
        n += this.W1.rows * this.W1.cols
        n += this.b1.cols
        n += this.W2.rows * this.W2.cols
        n += this.b2.cols
        n += this.Wout.rows * this.Wout.cols
        n += this.ln1.cols
        n += this.ln2.cols
        n += this.lnf.cols
        return n
    }
}

// 全部参数对应的梯度（结构与 Params 一一对应）
struct Grad {
    var dE: Mat
    var dP: Mat
    var dWq: Mat
    var dWk: Mat
    var dWv: Mat
    var dW1: Mat
    var db1: Mat
    var dW2: Mat
    var db2: Mat
    var dWout: Mat
    var dln1: Mat
    var dln2: Mat
    var dlnf: Mat

    init(p: Params) {
        this.dE = Mat.zeros(p.E.rows, p.E.cols)
        this.dP = Mat.zeros(p.P.rows, p.P.cols)
        this.dWq = Mat.zeros(p.Wq.rows, p.Wq.cols)
        this.dWk = Mat.zeros(p.Wk.rows, p.Wk.cols)
        this.dWv = Mat.zeros(p.Wv.rows, p.Wv.cols)
        this.dW1 = Mat.zeros(p.W1.rows, p.W1.cols)
        this.db1 = Mat.zeros(1, p.b1.cols)
        this.dW2 = Mat.zeros(p.W2.rows, p.W2.cols)
        this.db2 = Mat.zeros(1, p.b2.cols)
        this.dWout = Mat.zeros(p.Wout.rows, p.Wout.cols)
        this.dln1 = Mat.zeros(1, p.ln1.cols)
        this.dln2 = Mat.zeros(1, p.ln2.cols)
        this.dlnf = Mat.zeros(1, p.lnf.cols)
    }

    // 全部梯度清零
    func zero(): Unit {
        zeroMat(this.dE); zeroMat(this.dP)
        zeroMat(this.dWq); zeroMat(this.dWk); zeroMat(this.dWv)
        zeroMat(this.dW1); zeroMat(this.db1)
        zeroMat(this.dW2); zeroMat(this.db2)
        zeroMat(this.dWout)
        zeroMat(this.dln1); zeroMat(this.dln2); zeroMat(this.dlnf)
    }
}

func zeroMat(m: Mat): Unit {
    for (i in 0..m.data.size) { m.data[i] = 0.0 }
}

// AdamW 优化器状态
struct AdamState {
    var mE: Mat; var vE: Mat
    var mP: Mat; var vP: Mat
    var mWq: Mat; var vWq: Mat
    var mWk: Mat; var vWk: Mat
    var mWv: Mat; var vWv: Mat
    var mW1: Mat; var vW1: Mat
    var mb1: Mat; var vb1: Mat
    var mW2: Mat; var vW2: Mat
    var mb2: Mat; var vb2: Mat
    var mWout: Mat; var vWout: Mat
    var ml1: Mat; var vl1: Mat
    var ml2: Mat; var vl2: Mat
    var mlf: Mat; var vlf: Mat

    init(p: Params) {
        this.mE = Mat.zeros(p.E.rows, p.E.cols); this.vE = Mat.zeros(p.E.rows, p.E.cols)
        this.mP = Mat.zeros(p.P.rows, p.P.cols); this.vP = Mat.zeros(p.P.rows, p.P.cols)
        this.mWq = Mat.zeros(p.Wq.rows, p.Wq.cols); this.vWq = Mat.zeros(p.Wq.rows, p.Wq.cols)
        this.mWk = Mat.zeros(p.Wk.rows, p.Wk.cols); this.vWk = Mat.zeros(p.Wk.rows, p.Wk.cols)
        this.mWv = Mat.zeros(p.Wv.rows, p.Wv.cols); this.vWv = Mat.zeros(p.Wv.rows, p.Wv.cols)
        this.mW1 = Mat.zeros(p.W1.rows, p.W1.cols); this.vW1 = Mat.zeros(p.W1.rows, p.W1.cols)
        this.mb1 = Mat.zeros(1, p.b1.cols); this.vb1 = Mat.zeros(1, p.b1.cols)
        this.mW2 = Mat.zeros(p.W2.rows, p.W2.cols); this.vW2 = Mat.zeros(p.W2.rows, p.W2.cols)
        this.mb2 = Mat.zeros(1, p.b2.cols); this.vb2 = Mat.zeros(1, p.b2.cols)
        this.mWout = Mat.zeros(p.Wout.rows, p.Wout.cols); this.vWout = Mat.zeros(p.Wout.rows, p.Wout.cols)
        this.ml1 = Mat.zeros(1, p.ln1.cols); this.vl1 = Mat.zeros(1, p.ln1.cols)
        this.ml2 = Mat.zeros(1, p.ln2.cols); this.vl2 = Mat.zeros(1, p.ln2.cols)
        this.mlf = Mat.zeros(1, p.lnf.cols); this.vlf = Mat.zeros(1, p.lnf.cols)
    }
}

// 前向缓存：保存反向传播需要的中间量
struct Cache {
    var x: Mat          // 嵌入输出 (T, D)
    var a1: Mat; var invRms1: Array<Float64>   // 第一个 RMSNorm
    var q: Mat; var k: Mat; var v: Mat
    var attn: Mat       // softmax 注意力权重 (T, T)
    var attnOut: Mat    // 注意力输出 (T, D)
    var residual1: Mat  // 第一个残差后的结果
    var a2: Mat; var invRms2: Array<Float64>   // 第二个 RMSNorm
    var h: Mat          // FFN 隐藏层 (T, HIDDEN)
    var reluH: Mat
    var ffnOut: Mat
    var residual2: Mat  // 第二个残差后的结果
    var af: Mat; var invRmsf: Array<Float64>   // 最终 RMSNorm
    var final: Mat      // 输出 logits (T, V)

    init(x: Mat, a1: Mat, inv1: Array<Float64>, q: Mat, k: Mat, v: Mat,
         attn: Mat, attnOut: Mat, residual1: Mat, a2: Mat, inv2: Array<Float64>,
         h: Mat, reluH: Mat, ffnOut: Mat, residual2: Mat, af: Mat,
         invf: Array<Float64>, final: Mat) {
        this.x = x
        this.a1 = a1
        this.invRms1 = inv1
        this.q = q
        this.k = k
        this.v = v
        this.attn = attn
        this.attnOut = attnOut
        this.residual1 = residual1
        this.a2 = a2
        this.invRms2 = inv2
        this.h = h
        this.reluH = reluH
        this.ffnOut = ffnOut
        this.residual2 = residual2
        this.af = af
        this.invRmsf = invf
        this.final = final
    }
}

// 前向传播：输入 token id 序列 (长度 T)，返回 logits (T, V) 和缓存
func forward(p: Params, tokens: Array<Int64>): (Mat, Cache) {
    // 1. 嵌入 + 位置编码
    let x = Mat.zeros(T, D)
    for (t in 0..T) {
        let id = tokens[t]
        for (d in 0..D) {
            x.set(t, d, p.E.get(id, d) + p.P.get(t, d))
        }
    }

    // 2. 第一个 RMSNorm
    let (a1, inv1) = rmsnormForward(x, p.ln1)

    // 3. Q K V 投影
    let q = matmul(a1, p.Wq)
    let k = matmul(a1, p.Wk)
    let v = matmul(a1, p.Wv)

    // 4. 因果自注意力 scores = Q K^T / sqrt(D)
    let kt = transpose(k)
    let scores = matmul(q, kt)
    let invSqrtD = 1.0 / sqrt(Float64(D))
    scores.scaleInPlace(invSqrtD)
    // 加因果 mask：上三角置 -inf（用一个大负数）
    for (i in 0..T) {
        for (j in (i + 1)..T) {
            scores.set(i, j, -1e9)
        }
    }
    let attn = softmaxRows(scores)
    let attnOut = matmul(attn, v)

    // 5. 残差连接 1
    let residual1 = x.copy()
    residual1.addInPlace(attnOut)

    // 6. 第二个 RMSNorm
    let (a2, inv2) = rmsnormForward(residual1, p.ln2)

    // 7. FFN: h = a2 @ W1 + b1, relu, then @ W2 + b2
    var h = matmul(a2, p.W1)
    for (t in 0..T) {
        for (i in 0..HIDDEN) {
            h.set(t, i, h.get(t, i) + p.b1.get(0, i))
        }
    }
    let reluH = relu(h)
    var ffnOut = matmul(reluH, p.W2)
    for (t in 0..T) {
        for (d in 0..D) {
            ffnOut.set(t, d, ffnOut.get(t, d) + p.b2.get(0, d))
        }
    }

    // 8. 残差连接 2
    let residual2 = residual1.copy()
    residual2.addInPlace(ffnOut)

    // 9. 最终 RMSNorm
    let (af, invf) = rmsnormForward(residual2, p.lnf)

    // 10. 输出投影
    let logits = matmul(af, p.Wout)

    let cache = Cache(x, a1, inv1, q, k, v, attn, attnOut, residual1,
                      a2, inv2, h, reluH, ffnOut, residual2, af, invf, logits.copy())
    return (logits, cache)
}

// 反向传播：给定输入 tokens、目标 ids、前向缓存，把梯度累加进 g
// 返回平均交叉熵 loss
func backward(p: Params, g: Grad, tokens: Array<Int64>, targets: Array<Int64>, c: Cache): Float64 {
    // 1. 输出层 softmax + cross entropy（cache.final 存的是 logits）
    let logitsP = softmaxRows(c.final)
    var loss = 0.0
    // dlogits = softmax - onehot，除以 T 做平均
    let dlogits = Mat.zeros(c.final.rows, c.final.cols)
    for (t in 0..T) {
        let target = targets[t]
        for (v in 0..c.final.cols) {
            let one = if (v == target) { 1.0 } else { 0.0 }
            let val = (logitsP.get(t, v) - one) / Float64(T)
            dlogits.set(t, v, val)
        }
        loss -= log(logitsP.get(t, target) + 1e-12)
    }
    loss /= Float64(T)

    // 2. 输出投影梯度：dWout = af^T @ dlogits, daf = dlogits @ Wout^T
    let afT = transpose(c.af)
    let dWout = matmul(afT, dlogits)
    g.dWout.addInPlace(dWout)
    let woutT = transpose(p.Wout)
    var daf = matmul(dlogits, woutT)

    // 3. 最终 RMSNorm 反向
    let (dres2, dlnf) = rmsnormBackward(daf, c.residual2, p.lnf, c.invRmsf)
    g.dlnf.addInPlace(dlnf)

    // 4. FFN 反向
    // dffnOut = dres2（残差分支：dres2 直接流过 FFN 输出）
    let dffnOut = dres2.copy()
    // db2 = sum over t of dffnOut
    for (t in 0..T) {
        for (d in 0..D) { g.db2.data[d] += dffnOut.get(t, d) }
    }
    // dW2 = reluH^T @ dffnOut
    let reluHT = transpose(c.reluH)
    g.dW2.addInPlace(matmul(reluHT, dffnOut))
    // dreluH = dffnOut @ W2^T
    let w2T = transpose(p.W2)
    let dreluH = matmul(dffnOut, w2T)
    // dh = dreluH * relu'(h)
    let dh = reluBackward(c.h, dreluH)
    // db1 = sum over t of dh
    for (t in 0..T) {
        for (i in 0..HIDDEN) { g.db1.data[i] += dh.get(t, i) }
    }
    // dW1 = a2^T @ dh
    let a2T = transpose(c.a2)
    g.dW1.addInPlace(matmul(a2T, dh))
    // da2 = dh @ W1^T
    let w1T = transpose(p.W1)
    var da2 = matmul(dh, w1T)
    // 第二个 RMSNorm 反向
    let (dres1b, dln2) = rmsnormBackward(da2, c.residual1, p.ln2, c.invRms2)
    g.dln2.addInPlace(dln2)

    // 5. 注意力反向
    // dres2 是对 residual2 的总梯度；residual2 = residual1 + ffnOut，
    // 而 residual1 分支的梯度 = dres2（直连） + dres1b（FFN 分支回传）
    let dres1total = dres2.copy()
    dres1total.addInPlace(dres1b)

    // dattnOut = dres1total（残差1的注意力分支）
    let dattnOut = dres1total.copy()
    // dV = attn^T @ dattnOut
    let attnT = transpose(c.attn)
    let dV = matmul(attnT, dattnOut)
    // dattn = dattnOut @ V^T
    let vT = transpose(c.v)
    let dattn = matmul(dattnOut, vT)
    // dscores = softmax backward
    let dscores = softmaxRowsBackward(c.attn, dattn)
    // dQ = dscores @ K / sqrt(D)
    let invSqrtD = 1.0 / sqrt(Float64(D))
    let dQscaled = matmul(dscores, c.k)
    let dQ = dQscaled.copy(); dQ.scaleInPlace(invSqrtD)
    // dK = dscores^T @ Q / sqrt(D)
    let dscoresT = transpose(dscores)
    let dKscaled = matmul(dscoresT, c.q)
    let dK = dKscaled.copy(); dK.scaleInPlace(invSqrtD)
    // dWq = a1^T @ dQ, 等
    let a1T = transpose(c.a1)
    g.dWq.addInPlace(matmul(a1T, dQ))
    g.dWk.addInPlace(matmul(a1T, dK))
    g.dWv.addInPlace(matmul(a1T, dV))
    // da1 = dQ @ Wq^T + dK @ Wk^T + dV @ Wv^T
    let wqT = transpose(p.Wq); let wkT = transpose(p.Wk); let wvT = transpose(p.Wv)
    var da1 = matmul(dQ, wqT)
    da1.addInPlace(matmul(dK, wkT))
    da1.addInPlace(matmul(dV, wvT))
    // 第一个 RMSNorm 反向
    let (dx, dln1) = rmsnormBackward(da1, c.x, p.ln1, c.invRms1)
    g.dln1.addInPlace(dln1)

    // 6. 梯度流回嵌入：dx = dE[token] + dP[t]
    for (t in 0..T) {
        let id = tokens[t]
        for (d in 0..D) {
            g.dE.set(id, d, g.dE.get(id, d) + dx.get(t, d))
            g.dP.set(t, d, g.dP.get(t, d) + dx.get(t, d))
        }
    }

    return loss
}

// 用 AdamW 更新参数
func adamStep(p: Params, g: Grad, s: AdamState, lr: Float64, beta1: Float64,
              beta2: Float64, eps: Float64, wd: Float64, step: Int64): Unit {
    let bc1 = 1.0 - pow(beta1, Float64(step))
    let bc2 = 1.0 - pow(beta2, Float64(step))
    updateMat(p.E, g.dE, s.mE, s.vE, lr, beta1, beta2, eps, wd, bc1, bc2)
    updateMat(p.P, g.dP, s.mP, s.vP, lr, beta1, beta2, eps, wd, bc1, bc2)
    updateMat(p.Wq, g.dWq, s.mWq, s.vWq, lr, beta1, beta2, eps, wd, bc1, bc2)
    updateMat(p.Wk, g.dWk, s.mWk, s.vWk, lr, beta1, beta2, eps, wd, bc1, bc2)
    updateMat(p.Wv, g.dWv, s.mWv, s.vWv, lr, beta1, beta2, eps, wd, bc1, bc2)
    updateMat(p.W1, g.dW1, s.mW1, s.vW1, lr, beta1, beta2, eps, wd, bc1, bc2)
    updateMat(p.b1, g.db1, s.mb1, s.vb1, lr, beta1, beta2, eps, wd, bc1, bc2)
    updateMat(p.W2, g.dW2, s.mW2, s.vW2, lr, beta1, beta2, eps, wd, bc1, bc2)
    updateMat(p.b2, g.db2, s.mb2, s.vb2, lr, beta1, beta2, eps, wd, bc1, bc2)
    updateMat(p.Wout, g.dWout, s.mWout, s.vWout, lr, beta1, beta2, eps, wd, bc1, bc2)
    updateMat(p.ln1, g.dln1, s.ml1, s.vl1, lr, beta1, beta2, eps, 0.0, bc1, bc2)
    updateMat(p.ln2, g.dln2, s.ml2, s.vl2, lr, beta1, beta2, eps, 0.0, bc1, bc2)
    updateMat(p.lnf, g.dlnf, s.mlf, s.vlf, lr, beta1, beta2, eps, 0.0, bc1, bc2)
}

func updateMat(param: Mat, grad: Mat, m: Mat, v: Mat, lr: Float64,
               beta1: Float64, beta2: Float64, eps: Float64, wd: Float64,
               bc1: Float64, bc2: Float64): Unit {
    for (i in 0..param.data.size) {
        var gr = grad.data[i]
        // 梯度裁剪（全局按元素，简化）
        if (gr > 1.0) { gr = 1.0 }
        if (gr < -1.0) { gr = -1.0 }
        // AdamW：weight decay 直接作用于参数
        param.data[i] -= lr * wd * param.data[i]
        m.data[i] = beta1 * m.data[i] + (1.0 - beta1) * gr
        v.data[i] = beta2 * v.data[i] + (1.0 - beta2) * gr * gr
        let mhat = m.data[i] / bc1
        let vhat = v.data[i] / bc2
        param.data[i] -= lr * mhat / (sqrt(vhat) + eps)
    }
}
