// model.cj —— 单层 decoder-only Transformer（RoPE + SwiGLU + 权重绑定）
// 架构：TokenEmbedding -> [RMSNorm -> RoPE 因果自注意力 -> 残差
//       -> RMSNorm -> SwiGLU FFN -> 残差] -> RMSNorm -> 输出投影(E^T) -> softmax
// 输出投影与 TokenEmbedding 共享权重；位置编码由 RoPE 提供，无独立 P 矩阵。
// 全部前向与反向传播手写，不依赖任何深度学习框架。
import std.math.*
import std.random.*

// 超参数常量
let D: Int64 = 48          // 嵌入维度（必须为偶数，供 RoPE 配对）
let T: Int64 = 24          // 上下文长度
let HIDDEN: Int64 = 128    // SwiGLU 隐藏维度（约 8/3 D，Llama 系常用比例）
let ROPE_THETA: Float64 = 10000.0

// RoPE 频率：theta_i = 10000^(-2i/D)
func ropeFreq(i: Int64): Float64 {
    return pow(ROPE_THETA, -Float64(2 * i) / Float64(D))
}

// RoPE 前向：对每个位置 t、维度对 (2i, 2i+1) 施加二维旋转
func ropeForward(x: Mat): Mat {
    let out = Mat.zeros(x.rows, x.cols)
    let half = x.cols / 2
    for (t in 0..x.rows) {
        for (i in 0..half) {
            let angle = Float64(t) * ropeFreq(i)
            let c = cos(angle)
            let s = sin(angle)
            let x0 = x.get(t, 2 * i)
            let x1 = x.get(t, 2 * i + 1)
            out.set(t, 2 * i, x0 * c - x1 * s)
            out.set(t, 2 * i + 1, x0 * s + x1 * c)
        }
    }
    return out
}

// RoPE 反向：旋转矩阵正交，逆旋转即角度取负（R^T）
func ropeBackward(dx: Mat): Mat {
    let out = Mat.zeros(dx.rows, dx.cols)
    let half = dx.cols / 2
    for (t in 0..dx.rows) {
        for (i in 0..half) {
            let angle = Float64(t) * ropeFreq(i)
            let c = cos(angle)
            let s = sin(angle)
            let d0 = dx.get(t, 2 * i)
            let d1 = dx.get(t, 2 * i + 1)
            out.set(t, 2 * i, d0 * c + d1 * s)
            out.set(t, 2 * i + 1, -d0 * s + d1 * c)
        }
    }
    return out
}

// 模型全部参数
struct Params {
    var E: Mat     // (V, D) 词表嵌入，同时作为输出投影矩阵（logits = af @ E^T）
    var Wq: Mat    // (D, D)
    var Wk: Mat
    var Wv: Mat
    var W1: Mat    // (D, HIDDEN) SwiGLU 线性分支
    var b1: Mat    // (1, HIDDEN)
    var W3: Mat    // (D, HIDDEN) SwiGLU 门控分支
    var b3: Mat    // (1, HIDDEN)
    var W2: Mat    // (HIDDEN, D)
    var b2: Mat    // (1, D)
    var ln1: Mat   // (1, D)
    var ln2: Mat   // (1, D)
    var lnf: Mat   // (1, D)

    init(V: Int64, rng: Random) {
        let s = 0.08
        this.E = Mat.randn(V, D, rng, s)
        this.Wq = Mat.randn(D, D, rng, s)
        this.Wk = Mat.randn(D, D, rng, s)
        this.Wv = Mat.randn(D, D, rng, s)
        this.W1 = Mat.randn(D, HIDDEN, rng, s)
        this.b1 = Mat.zeros(1, HIDDEN)
        this.W3 = Mat.randn(D, HIDDEN, rng, s)
        this.b3 = Mat.zeros(1, HIDDEN)
        this.W2 = Mat.randn(HIDDEN, D, rng, s)
        this.b2 = Mat.zeros(1, D)
        this.ln1 = Mat(1, D, Array<Float64>(D, repeat: 1.0))
        this.ln2 = Mat(1, D, Array<Float64>(D, repeat: 1.0))
        this.lnf = Mat(1, D, Array<Float64>(D, repeat: 1.0))
    }

    // 参数个数
    func count(): Int64 {
        var n: Int64 = 0
        n += this.E.rows * this.E.cols
        n += this.Wq.rows * this.Wq.cols
        n += this.Wk.rows * this.Wk.cols
        n += this.Wv.rows * this.Wv.cols
        n += this.W1.rows * this.W1.cols + this.b1.cols
        n += this.W3.rows * this.W3.cols + this.b3.cols
        n += this.W2.rows * this.W2.cols + this.b2.cols
        n += this.ln1.cols + this.ln2.cols + this.lnf.cols
        return n
    }
}

// 全部参数对应的梯度（结构与 Params 一一对应）
struct Grad {
    var dE: Mat    // 同时累加嵌入查表梯度与输出投影梯度
    var dWq: Mat
    var dWk: Mat
    var dWv: Mat
    var dW1: Mat
    var db1: Mat
    var dW3: Mat
    var db3: Mat
    var dW2: Mat
    var db2: Mat
    var dln1: Mat
    var dln2: Mat
    var dlnf: Mat

    init(p: Params) {
        this.dE = Mat.zeros(p.E.rows, p.E.cols)
        this.dWq = Mat.zeros(p.Wq.rows, p.Wq.cols)
        this.dWk = Mat.zeros(p.Wk.rows, p.Wk.cols)
        this.dWv = Mat.zeros(p.Wv.rows, p.Wv.cols)
        this.dW1 = Mat.zeros(p.W1.rows, p.W1.cols)
        this.db1 = Mat.zeros(1, p.b1.cols)
        this.dW3 = Mat.zeros(p.W3.rows, p.W3.cols)
        this.db3 = Mat.zeros(1, p.b3.cols)
        this.dW2 = Mat.zeros(p.W2.rows, p.W2.cols)
        this.db2 = Mat.zeros(1, p.b2.cols)
        this.dln1 = Mat.zeros(1, p.ln1.cols)
        this.dln2 = Mat.zeros(1, p.ln2.cols)
        this.dlnf = Mat.zeros(1, p.lnf.cols)
    }

    func zero(): Unit {
        zeroMat(this.dE)
        zeroMat(this.dWq); zeroMat(this.dWk); zeroMat(this.dWv)
        zeroMat(this.dW1); zeroMat(this.db1)
        zeroMat(this.dW3); zeroMat(this.db3)
        zeroMat(this.dW2); zeroMat(this.db2)
        zeroMat(this.dln1); zeroMat(this.dln2); zeroMat(this.dlnf)
    }
}

func zeroMat(m: Mat): Unit {
    for (i in 0..m.data.size) { m.data[i] = 0.0 }
}

// AdamW 优化器状态
struct AdamState {
    var mE: Mat; var vE: Mat
    var mWq: Mat; var vWq: Mat
    var mWk: Mat; var vWk: Mat
    var mWv: Mat; var vWv: Mat
    var mW1: Mat; var vW1: Mat
    var mb1: Mat; var vb1: Mat
    var mW3: Mat; var vW3: Mat
    var mb3: Mat; var vb3: Mat
    var mW2: Mat; var vW2: Mat
    var mb2: Mat; var vb2: Mat
    var ml1: Mat; var vl1: Mat
    var ml2: Mat; var vl2: Mat
    var mlf: Mat; var vlf: Mat

    init(p: Params) {
        this.mE = Mat.zeros(p.E.rows, p.E.cols); this.vE = Mat.zeros(p.E.rows, p.E.cols)
        this.mWq = Mat.zeros(p.Wq.rows, p.Wq.cols); this.vWq = Mat.zeros(p.Wq.rows, p.Wq.cols)
        this.mWk = Mat.zeros(p.Wk.rows, p.Wk.cols); this.vWk = Mat.zeros(p.Wk.rows, p.Wk.cols)
        this.mWv = Mat.zeros(p.Wv.rows, p.Wv.cols); this.vWv = Mat.zeros(p.Wv.rows, p.Wv.cols)
        this.mW1 = Mat.zeros(p.W1.rows, p.W1.cols); this.vW1 = Mat.zeros(p.W1.rows, p.W1.cols)
        this.mb1 = Mat.zeros(1, p.b1.cols); this.vb1 = Mat.zeros(1, p.b1.cols)
        this.mW3 = Mat.zeros(p.W3.rows, p.W3.cols); this.vW3 = Mat.zeros(p.W3.rows, p.W3.cols)
        this.mb3 = Mat.zeros(1, p.b3.cols); this.vb3 = Mat.zeros(1, p.b3.cols)
        this.mW2 = Mat.zeros(p.W2.rows, p.W2.cols); this.vW2 = Mat.zeros(p.W2.rows, p.W2.cols)
        this.mb2 = Mat.zeros(1, p.b2.cols); this.vb2 = Mat.zeros(1, p.b2.cols)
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
    var qRot: Mat; var kRot: Mat               // RoPE 旋转后的 Q/K
    var attn: Mat       // softmax 注意力权重 (T, T)
    var attnOut: Mat    // 注意力输出 (T, D)
    var residual1: Mat  // 第一个残差后的结果
    var a2: Mat; var invRms2: Array<Float64>   // 第二个 RMSNorm
    var h1: Mat; var h2: Mat                   // SwiGLU 两路线性输出
    var siluH1: Mat; var gluH: Mat             // SiLU 输出与门控乘积
    var ffnOut: Mat
    var residual2: Mat  // 第二个残差后的结果
    var af: Mat; var invRmsf: Array<Float64>   // 最终 RMSNorm
    var final: Mat      // 输出 logits (T, V)

    init(x: Mat, a1: Mat, inv1: Array<Float64>, q: Mat, k: Mat, v: Mat,
         qRot: Mat, kRot: Mat, attn: Mat, attnOut: Mat, residual1: Mat,
         a2: Mat, inv2: Array<Float64>, h1: Mat, h2: Mat, siluH1: Mat,
         gluH: Mat, ffnOut: Mat, residual2: Mat, af: Mat,
         invf: Array<Float64>, final: Mat) {
        this.x = x
        this.a1 = a1
        this.invRms1 = inv1
        this.q = q
        this.k = k
        this.v = v
        this.qRot = qRot
        this.kRot = kRot
        this.attn = attn
        this.attnOut = attnOut
        this.residual1 = residual1
        this.a2 = a2
        this.invRms2 = inv2
        this.h1 = h1
        this.h2 = h2
        this.siluH1 = siluH1
        this.gluH = gluH
        this.ffnOut = ffnOut
        this.residual2 = residual2
        this.af = af
        this.invRmsf = invf
        this.final = final
    }
}

// 前向传播：输入 token id 序列 (长度 T)，返回 logits (T, V) 和缓存
func forward(p: Params, tokens: Array<Int64>): (Mat, Cache) {
    // 1. 词表嵌入（位置信息由 RoPE 注入）
    let x = Mat.zeros(T, D)
    for (t in 0..T) {
        let id = tokens[t]
        for (d in 0..D) {
            x.set(t, d, p.E.get(id, d))
        }
    }

    // 2. 第一个 RMSNorm
    let (a1, inv1) = rmsnormForward(x, p.ln1)

    // 3. Q K V 投影 + RoPE 旋转
    let q = matmul(a1, p.Wq)
    let k = matmul(a1, p.Wk)
    let v = matmul(a1, p.Wv)
    let qRot = ropeForward(q)
    let kRot = ropeForward(k)

    // 4. 因果自注意力 scores = Q_rot K_rot^T / sqrt(D)
    let kt = transpose(kRot)
    let scores = matmul(qRot, kt)
    let invSqrtD = 1.0 / sqrt(Float64(D))
    scores.scaleInPlace(invSqrtD)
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

    // 7. SwiGLU FFN: silu(a2@W1+b1) * (a2@W3+b3) @ W2 + b2
    let h1 = matmul(a2, p.W1)
    let h2 = matmul(a2, p.W3)
    for (t in 0..T) {
        for (i in 0..HIDDEN) {
            h1.set(t, i, h1.get(t, i) + p.b1.get(0, i))
            h2.set(t, i, h2.get(t, i) + p.b3.get(0, i))
        }
    }
    let siluH1 = silu(h1)
    let gluH = elemMul(siluH1, h2)
    let ffnOut = matmul(gluH, p.W2)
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

    // 10. 输出投影（权重绑定：使用 E^T）
    let logits = matmul(af, transpose(p.E))

    return (logits, Cache(x, a1, inv1, q, k, v, qRot, kRot, attn, attnOut,
                          residual1, a2, inv2, h1, h2, siluH1, gluH, ffnOut,
                          residual2, af, invf, logits.copy()))
}

// 仅计算平均交叉熵 loss（供梯度数值检验使用）
func lossOnly(p: Params, tokens: Array<Int64>, targets: Array<Int64>): Float64 {
    let (logits, _) = forward(p, tokens)
    let probs = softmaxRows(logits)
    var loss = 0.0
    for (t in 0..T) {
        loss -= log(probs.get(t, targets[t]) + 1e-12)
    }
    return loss / Float64(T)
}

// 反向传播：给定输入 tokens、目标 ids、前向缓存，把梯度累加进 g
// 返回平均交叉熵 loss
func backward(p: Params, g: Grad, tokens: Array<Int64>, targets: Array<Int64>, c: Cache): Float64 {
    // 1. 输出层 softmax + cross entropy
    let logitsP = softmaxRows(c.final)
    var loss = 0.0
    let dlogits = Mat.zeros(c.final.rows, c.final.cols)
    for (t in 0..T) {
        let target = targets[t]
        for (v in 0..c.final.cols) {
            let one = if (v == target) { 1.0 } else { 0.0 }
            dlogits.set(t, v, (logitsP.get(t, v) - one) / Float64(T))
        }
        loss -= log(logitsP.get(t, target) + 1e-12)
    }
    loss /= Float64(T)

    // 2. 权重绑定输出投影梯度：logits[t,v] = sum_d af[t,d] * E[v,d]
    //    dE[v,d] += sum_t dlogits[t,v] * af[t,d] = (dlogits^T @ af)[v,d]
    //    daf[t,d] = sum_v dlogits[t,v] * E[v,d]  = (dlogits @ E)[t,d]
    g.dE.addInPlace(matmul(transpose(dlogits), c.af))
    let daf = matmul(dlogits, p.E)

    // 3. 最终 RMSNorm 反向
    let (dres2, dlnf) = rmsnormBackward(daf, c.residual2, p.lnf, c.invRmsf)
    g.dlnf.addInPlace(dlnf)

    // 4. SwiGLU FFN 反向
    let dffnOut = dres2.copy()
    for (t in 0..T) {
        for (d in 0..D) { g.db2.data[d] += dffnOut.get(t, d) }
    }
    g.dW2.addInPlace(matmul(transpose(c.gluH), dffnOut))
    let dgluH = matmul(dffnOut, transpose(p.W2))
    // 分支 1：silu(h1) * h2
    let dh1 = elemMul(siluBackward(c.h1, dgluH), c.h2)
    // 分支 2：h2 * silu(h1)
    let dh2 = elemMul(dgluH, c.siluH1)
    for (t in 0..T) {
        for (i in 0..HIDDEN) {
            g.db1.data[i] += dh1.get(t, i)
            g.db3.data[i] += dh2.get(t, i)
        }
    }
    g.dW1.addInPlace(matmul(transpose(c.a2), dh1))
    g.dW3.addInPlace(matmul(transpose(c.a2), dh2))
    let da2 = matmul(dh1, transpose(p.W1))
    da2.addInPlace(matmul(dh2, transpose(p.W3)))
    let (dres1b, dln2) = rmsnormBackward(da2, c.residual1, p.ln2, c.invRms2)
    g.dln2.addInPlace(dln2)

    // 5. 注意力反向
    let dres1total = dres2.copy()
    dres1total.addInPlace(dres1b)
    let dattnOut = dres1total.copy()
    let dV = matmul(transpose(c.attn), dattnOut)
    let dattn = matmul(dattnOut, transpose(c.v))
    let dscores = softmaxRowsBackward(c.attn, dattn)
    // 因果 mask 区域梯度置零
    for (i in 0..T) {
        for (j in (i + 1)..T) { dscores.set(i, j, 0.0) }
    }
    let invSqrtD = 1.0 / sqrt(Float64(D))
    let dQrot = matmul(dscores, c.kRot)
    dQrot.scaleInPlace(invSqrtD)
    let dKrot = matmul(transpose(dscores), c.qRot)
    dKrot.scaleInPlace(invSqrtD)
    let dQ = ropeBackward(dQrot)
    let dK = ropeBackward(dKrot)
    let a1T = transpose(c.a1)
    g.dWq.addInPlace(matmul(a1T, dQ))
    g.dWk.addInPlace(matmul(a1T, dK))
    g.dWv.addInPlace(matmul(a1T, dV))
    let da1 = matmul(dQ, transpose(p.Wq))
    da1.addInPlace(matmul(dK, transpose(p.Wk)))
    da1.addInPlace(matmul(dV, transpose(p.Wv)))
    let (dx, dln1) = rmsnormBackward(da1, c.x, p.ln1, c.invRms1)
    g.dln1.addInPlace(dln1)
    // x 同时经残差直连进入 residual1，故需加上 dres1total
    dx.addInPlace(dres1total)

    // 6. 嵌入查表梯度（与输出投影梯度累加在同一 g.dE）
    for (t in 0..T) {
        let id = tokens[t]
        for (d in 0..D) {
            g.dE.set(id, d, g.dE.get(id, d) + dx.get(t, d))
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
    updateMat(p.Wq, g.dWq, s.mWq, s.vWq, lr, beta1, beta2, eps, wd, bc1, bc2)
    updateMat(p.Wk, g.dWk, s.mWk, s.vWk, lr, beta1, beta2, eps, wd, bc1, bc2)
    updateMat(p.Wv, g.dWv, s.mWv, s.vWv, lr, beta1, beta2, eps, wd, bc1, bc2)
    updateMat(p.W1, g.dW1, s.mW1, s.vW1, lr, beta1, beta2, eps, wd, bc1, bc2)
    updateMat(p.b1, g.db1, s.mb1, s.vb1, lr, beta1, beta2, eps, 0.0, bc1, bc2)
    updateMat(p.W3, g.dW3, s.mW3, s.vW3, lr, beta1, beta2, eps, wd, bc1, bc2)
    updateMat(p.b3, g.db3, s.mb3, s.vb3, lr, beta1, beta2, eps, 0.0, bc1, bc2)
    updateMat(p.W2, g.dW2, s.mW2, s.vW2, lr, beta1, beta2, eps, wd, bc1, bc2)
    updateMat(p.b2, g.db2, s.mb2, s.vb2, lr, beta1, beta2, eps, 0.0, bc1, bc2)
    updateMat(p.ln1, g.dln1, s.ml1, s.vl1, lr, beta1, beta2, eps, 0.0, bc1, bc2)
    updateMat(p.ln2, g.dln2, s.ml2, s.vl2, lr, beta1, beta2, eps, 0.0, bc1, bc2)
    updateMat(p.lnf, g.dlnf, s.mlf, s.vlf, lr, beta1, beta2, eps, 0.0, bc1, bc2)
}

func updateMat(param: Mat, grad: Mat, m: Mat, v: Mat, lr: Float64,
               beta1: Float64, beta2: Float64, eps: Float64, wd: Float64,
               bc1: Float64, bc2: Float64): Unit {
    for (i in 0..param.data.size) {
        var gr = grad.data[i]
        if (gr > 1.0) { gr = 1.0 }
        if (gr < -1.0) { gr = -1.0 }
        param.data[i] -= lr * wd * param.data[i]
        m.data[i] = beta1 * m.data[i] + (1.0 - beta1) * gr
        v.data[i] = beta2 * v.data[i] + (1.0 - beta2) * gr * gr
        let mhat = m.data[i] / bc1
        let vhat = v.data[i] / bc2
        param.data[i] -= lr * mhat / (sqrt(vhat) + eps)
    }
}
