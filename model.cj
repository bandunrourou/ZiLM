// model.cj —— 单层 decoder-only Transformer（RoPE + SwiGLU + 权重绑定，Float32）
// 架构：TokenEmbedding -> [RMSNorm -> RoPE 因果自注意力 -> 残差
//       -> RMSNorm -> SwiGLU FFN -> 残差] -> RMSNorm -> 输出投影(E^T) -> softmax
// 输出投影与 TokenEmbedding 共享权重；位置编码由 RoPE 提供，无独立 P 矩阵。
// 全部前向与反向传播手写，不依赖任何深度学习框架。
// Workspace 预分配所有中间张量，训练期零临时分配，配合 spawn 数据并行。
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

// 预计算 RoPE 正余弦表（T × D/2），避免每个样本重复调用 pow/cos/sin
func ropeCosTable(): Array<Float32> {
    let half = D / 2
    let tab = Array<Float32>(T * half, repeat: 0.0)
    for (t in 0..T) {
        for (i in 0..half) { tab[t * half + i] = Float32(cos(Float64(t) * ropeFreq(i))) }
    }
    return tab
}

func ropeSinTable(): Array<Float32> {
    let half = D / 2
    let tab = Array<Float32>(T * half, repeat: 0.0)
    for (t in 0..T) {
        for (i in 0..half) { tab[t * half + i] = Float32(sin(Float64(t) * ropeFreq(i))) }
    }
    return tab
}

let ROPE_COS = ropeCosTable()
let ROPE_SIN = ropeSinTable()

// RoPE 前向：对每个位置 t、维度对 (2i, 2i+1) 施加二维旋转，写入 out
func ropeForwardInto(x: Mat, out: Mat): Unit {
    let half = x.cols / 2
    var t = 0
    while (t < x.rows) {
        var i = 0
        while (i < half) {
            let idx = t * half + i
            let c = ROPE_COS[idx]
            let s = ROPE_SIN[idx]
            let x0 = x.get(t, 2 * i)
            let x1 = x.get(t, 2 * i + 1)
            out.set(t, 2 * i, x0 * c - x1 * s)
            out.set(t, 2 * i + 1, x0 * s + x1 * c)
            i += 1
        }
        t += 1
    }
}

func ropeForward(x: Mat): Mat {
    let out = Mat.zeros(x.rows, x.cols)
    ropeForwardInto(x, out)
    return out
}

// RoPE 反向：旋转矩阵正交，逆旋转即角度取负（R^T）
func ropeBackwardInto(dx: Mat, out: Mat): Unit {
    let half = dx.cols / 2
    var t = 0
    while (t < dx.rows) {
        var i = 0
        while (i < half) {
            let idx = t * half + i
            let c = ROPE_COS[idx]
            let s = ROPE_SIN[idx]
            let d0 = dx.get(t, 2 * i)
            let d1 = dx.get(t, 2 * i + 1)
            out.set(t, 2 * i, d0 * c + d1 * s)
            out.set(t, 2 * i + 1, -d0 * s + d1 * c)
            i += 1
        }
        t += 1
    }
}

func ropeBackward(dx: Mat): Mat {
    let out = Mat.zeros(dx.rows, dx.cols)
    ropeBackwardInto(dx, out)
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
        let s: Float32 = 0.08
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
        this.ln1 = Mat(1, D, Array<Float32>(D, repeat: 1.0))
        this.ln2 = Mat(1, D, Array<Float32>(D, repeat: 1.0))
        this.lnf = Mat(1, D, Array<Float32>(D, repeat: 1.0))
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

// 工作区：预分配前向缓存与全部反向临时矩阵，每个并发任务独占一份，跨步复用
class Workspace {
    // 前向缓存（Cache 持有这些 Mat 的底层数组引用）
    var x: Mat; var a1: Mat; var inv1: Array<Float32>
    var q: Mat; var k: Mat; var v: Mat; var qRot: Mat; var kRot: Mat
    var attn: Mat; var attnOut: Mat; var residual1: Mat
    var a2: Mat; var inv2: Array<Float32>
    var h1: Mat; var h2: Mat; var siluH1: Mat; var gluH: Mat
    var ffnOut: Mat; var residual2: Mat
    var af: Mat; var invf: Array<Float32>
    var final: Mat
    // 前向临时
    var kt: Mat; var scores: Mat; var eT: Mat
    // 反向临时
    var logitsP: Mat; var dlogits: Mat; var dlogitsT: Mat; var daf: Mat
    var dffnOut: Mat; var dgluH: Mat; var dh1: Mat; var dh2: Mat
    var da2: Mat; var dres1b: Mat; var dres1total: Mat; var dres2: Mat
    var dlnTmp: Mat
    var dattnOut: Mat; var dV: Mat; var dattn: Mat; var dscores: Mat
    var dscoresT: Mat; var dQrot: Mat; var dKrot: Mat; var dQ: Mat; var dK: Mat
    var a1T: Mat; var da1: Mat; var dx: Mat
    var gluHT: Mat; var a2T: Mat; var W2T: Mat; var W1T: Mat; var W3T: Mat
    var attnT: Mat; var vT: Mat; var WqT: Mat; var WkT: Mat; var WvT: Mat
    // 梯度累加中转（避免覆盖已有结果与 g 的直接累加）
    var dEtmp: Mat; var dW2tmp: Mat; var dW1tmp: Mat; var dW3tmp: Mat
    var dW3out: Mat; var dWqtmp: Mat; var dWktmp: Mat; var dWvtmp: Mat
    var dWkout: Mat; var dWvout: Mat

    init(V: Int64) {
        this.x = Mat.zeros(T, D); this.a1 = Mat.zeros(T, D)
        this.inv1 = Array<Float32>(T, repeat: 0.0)
        this.q = Mat.zeros(T, D); this.k = Mat.zeros(T, D); this.v = Mat.zeros(T, D)
        this.qRot = Mat.zeros(T, D); this.kRot = Mat.zeros(T, D)
        this.attn = Mat.zeros(T, T); this.attnOut = Mat.zeros(T, D)
        this.residual1 = Mat.zeros(T, D)
        this.a2 = Mat.zeros(T, D); this.inv2 = Array<Float32>(T, repeat: 0.0)
        this.h1 = Mat.zeros(T, HIDDEN); this.h2 = Mat.zeros(T, HIDDEN)
        this.siluH1 = Mat.zeros(T, HIDDEN); this.gluH = Mat.zeros(T, HIDDEN)
        this.ffnOut = Mat.zeros(T, D); this.residual2 = Mat.zeros(T, D)
        this.af = Mat.zeros(T, D); this.invf = Array<Float32>(T, repeat: 0.0)
        this.final = Mat.zeros(T, V)
        this.kt = Mat.zeros(D, T); this.scores = Mat.zeros(T, T); this.eT = Mat.zeros(D, V)
        this.logitsP = Mat.zeros(T, V); this.dlogits = Mat.zeros(T, V)
        this.dlogitsT = Mat.zeros(V, T); this.daf = Mat.zeros(T, D)
        this.dffnOut = Mat.zeros(T, D); this.dgluH = Mat.zeros(T, HIDDEN)
        this.dh1 = Mat.zeros(T, HIDDEN); this.dh2 = Mat.zeros(T, HIDDEN)
        this.da2 = Mat.zeros(T, D); this.dres1b = Mat.zeros(T, D)
        this.dres1total = Mat.zeros(T, D); this.dres2 = Mat.zeros(T, D)
        this.dlnTmp = Mat.zeros(1, D)
        this.dattnOut = Mat.zeros(T, D); this.dV = Mat.zeros(T, D)
        this.dattn = Mat.zeros(T, D); this.dscores = Mat.zeros(T, T)
        this.dscoresT = Mat.zeros(T, T); this.dQrot = Mat.zeros(T, D)
        this.dKrot = Mat.zeros(T, D); this.dQ = Mat.zeros(T, D); this.dK = Mat.zeros(T, D)
        this.a1T = Mat.zeros(D, T); this.da1 = Mat.zeros(T, D); this.dx = Mat.zeros(T, D)
        this.gluHT = Mat.zeros(HIDDEN, T); this.a2T = Mat.zeros(D, T)
        this.W2T = Mat.zeros(D, HIDDEN); this.W1T = Mat.zeros(HIDDEN, D)
        this.W3T = Mat.zeros(HIDDEN, D)
        this.attnT = Mat.zeros(T, T); this.vT = Mat.zeros(D, T)
        this.WqT = Mat.zeros(D, D); this.WkT = Mat.zeros(D, D); this.WvT = Mat.zeros(D, D)
        this.dEtmp = Mat.zeros(V, D); this.dW2tmp = Mat.zeros(HIDDEN, D)
        this.dW1tmp = Mat.zeros(D, HIDDEN); this.dW3tmp = Mat.zeros(D, HIDDEN)
        this.dW3out = Mat.zeros(T, D)
        this.dWqtmp = Mat.zeros(D, D); this.dWktmp = Mat.zeros(D, D)
        this.dWvtmp = Mat.zeros(D, D)
        this.dWkout = Mat.zeros(T, D); this.dWvout = Mat.zeros(T, D)
    }
}

// 前向缓存：保存反向传播需要的中间量（底层数组来自 Workspace）
class Cache {
    var x: Mat          // 嵌入输出 (T, D)
    var a1: Mat; var invRms1: Array<Float32>
    var q: Mat; var k: Mat; var v: Mat
    var qRot: Mat; var kRot: Mat
    var attn: Mat       // softmax 注意力权重 (T, T)
    var attnOut: Mat    // 注意力输出 (T, D)
    var residual1: Mat
    var a2: Mat; var invRms2: Array<Float32>
    var h1: Mat; var h2: Mat
    var siluH1: Mat; var gluH: Mat
    var ffnOut: Mat
    var residual2: Mat
    var af: Mat; var invRmsf: Array<Float32>
    var final: Mat      // 输出 logits (T, V)

    init(x: Mat, a1: Mat, inv1: Array<Float32>, q: Mat, k: Mat, v: Mat,
         qRot: Mat, kRot: Mat, attn: Mat, attnOut: Mat, residual1: Mat,
         a2: Mat, inv2: Array<Float32>, h1: Mat, h2: Mat, siluH1: Mat,
         gluH: Mat, ffnOut: Mat, residual2: Mat, af: Mat,
         invf: Array<Float32>, final: Mat) {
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

// 前向传播：写入 ws 的缓冲区，返回 logits 和缓存（零临时分配）
func forwardInto(p: Params, tokens: Array<Int64>, ws: Workspace): (Mat, Cache) {
    // 1. 词表嵌入
    for (t in 0..T) {
        let id = tokens[t]
        for (d in 0..D) { ws.x.set(t, d, p.E.get(id, d)) }
    }

    // 2. 第一个 RMSNorm
    rmsnormForwardInto(ws.x, p.ln1, ws.a1, ws.inv1)

    // 3. Q K V 投影 + RoPE 旋转
    matmulInto(ws.a1, p.Wq, ws.q)
    matmulInto(ws.a1, p.Wk, ws.k)
    matmulInto(ws.a1, p.Wv, ws.v)
    ropeForwardInto(ws.q, ws.qRot)
    ropeForwardInto(ws.k, ws.kRot)

    // 4. 因果自注意力 scores = Q_rot K_rot^T / sqrt(D)
    transposeInto(ws.kRot, ws.kt)
    matmulInto(ws.qRot, ws.kt, ws.scores)
    let invSqrtD: Float32 = 1.0 / sqrt(Float32(D))
    ws.scores.scaleInPlace(invSqrtD)
    for (i in 0..T) {
        for (j in (i + 1)..T) { ws.scores.set(i, j, Float32(-1e9)) }
    }
    softmaxRowsInto(ws.scores, ws.attn)
    matmulInto(ws.attn, ws.v, ws.attnOut)

    // 5. 残差连接 1
    ws.x.copyInto(ws.residual1)
    ws.residual1.addInPlace(ws.attnOut)

    // 6. 第二个 RMSNorm
    rmsnormForwardInto(ws.residual1, p.ln2, ws.a2, ws.inv2)

    // 7. SwiGLU FFN
    matmulInto(ws.a2, p.W1, ws.h1)
    matmulInto(ws.a2, p.W3, ws.h2)
    for (t in 0..T) {
        for (i in 0..HIDDEN) {
            ws.h1.set(t, i, ws.h1.get(t, i) + p.b1.get(0, i))
            ws.h2.set(t, i, ws.h2.get(t, i) + p.b3.get(0, i))
        }
    }
    siluInto(ws.h1, ws.siluH1)
    elemMulInto(ws.siluH1, ws.h2, ws.gluH)
    matmulInto(ws.gluH, p.W2, ws.ffnOut)
    for (t in 0..T) {
        for (d in 0..D) { ws.ffnOut.set(t, d, ws.ffnOut.get(t, d) + p.b2.get(0, d)) }
    }

    // 8. 残差连接 2
    ws.residual1.copyInto(ws.residual2)
    ws.residual2.addInPlace(ws.ffnOut)

    // 9. 最终 RMSNorm
    rmsnormForwardInto(ws.residual2, p.lnf, ws.af, ws.invf)

    // 10. 输出投影（权重绑定：E^T）
    transposeInto(p.E, ws.eT)
    matmulInto(ws.af, ws.eT, ws.final)

    let c = Cache(ws.x, ws.a1, ws.inv1, ws.q, ws.k, ws.v, ws.qRot, ws.kRot,
                  ws.attn, ws.attnOut, ws.residual1, ws.a2, ws.inv2, ws.h1,
                  ws.h2, ws.siluH1, ws.gluH, ws.ffnOut, ws.residual2, ws.af,
                  ws.invf, ws.final)
    return (ws.final, c)
}

// 兼容包装：独立分配 Workspace（供 gradcheck 单次调用）
func forward(p: Params, tokens: Array<Int64>): (Mat, Cache) {
    let ws = Workspace(p.E.rows)
    return forwardInto(p, tokens, ws)
}

// 仅计算平均交叉熵 loss（供梯度数值检验使用）
func lossOnly(p: Params, tokens: Array<Int64>, targets: Array<Int64>): Float32 {
    let (logits, _) = forward(p, tokens)
    let probs = softmaxRows(logits)
    var loss: Float32 = 0.0
    for (t in 0..T) { loss -= log(probs.get(t, targets[t]) + Float32(1e-12)) }
    return loss / Float32(T)
}

func lossOnlyInto(p: Params, tokens: Array<Int64>, targets: Array<Int64>,
                  ws: Workspace): Float32 {
    let (logits, _) = forwardInto(p, tokens, ws)
    softmaxRowsInto(logits, ws.logitsP)
    var loss: Float32 = 0.0
    for (t in 0..T) { loss -= log(ws.logitsP.get(t, targets[t]) + Float32(1e-12)) }
    return loss / Float32(T)
}

// 反向传播：写入 ws 的缓冲区，把梯度累加进 g，返回平均交叉熵 loss（零临时分配）
func backwardInto(p: Params, g: Grad, tokens: Array<Int64>, targets: Array<Int64>,
                  c: Cache, ws: Workspace): Float32 {
    // 1. 输出层 softmax + cross entropy
    softmaxRowsInto(c.final, ws.logitsP)
    var loss: Float32 = 0.0
    zeroMat(ws.dlogits)
    for (t in 0..T) {
        let target = targets[t]
        for (v in 0..c.final.cols) {
            let one: Float32 = if (v == target) { 1.0 } else { 0.0 }
            ws.dlogits.set(t, v, (ws.logitsP.get(t, v) - one) / Float32(T))
        }
        loss -= log(ws.logitsP.get(t, target) + Float32(1e-12))
    }
    loss /= Float32(T)

    // 2. 权重绑定输出投影梯度
    transposeInto(ws.dlogits, ws.dlogitsT)
    matmulInto(ws.dlogitsT, c.af, ws.dEtmp)
    g.dE.addInPlace(ws.dEtmp)
    matmulInto(ws.dlogits, p.E, ws.daf)

    // 3. 最终 RMSNorm 反向
    rmsnormBackwardInto(ws.daf, c.residual2, p.lnf, c.invRmsf, ws.dres2, ws.dlnTmp)
    g.dlnf.addInPlace(ws.dlnTmp)

    // 4. SwiGLU FFN 反向
    ws.dres2.copyInto(ws.dffnOut)
    for (t in 0..T) {
        for (d in 0..D) { g.db2.data[d] += ws.dffnOut.get(t, d) }
    }
    transposeInto(c.gluH, ws.gluHT)
    matmulInto(ws.gluHT, ws.dffnOut, ws.dW2tmp)
    g.dW2.addInPlace(ws.dW2tmp)
    transposeInto(p.W2, ws.W2T)
    matmulInto(ws.dffnOut, ws.W2T, ws.dgluH)
    // 分支 1：silu(h1) * h2
    siluBackwardInto(c.h1, ws.dgluH, ws.dh1)
    elemMulInto(ws.dh1, c.h2, ws.dh1)
    // 分支 2：h2 * silu(h1)
    elemMulInto(ws.dgluH, c.siluH1, ws.dh2)
    for (t in 0..T) {
        for (i in 0..HIDDEN) {
            g.db1.data[i] += ws.dh1.get(t, i)
            g.db3.data[i] += ws.dh2.get(t, i)
        }
    }
    transposeInto(c.a2, ws.a2T)
    matmulInto(ws.a2T, ws.dh1, ws.dW1tmp)
    g.dW1.addInPlace(ws.dW1tmp)
    matmulInto(ws.a2T, ws.dh2, ws.dW3tmp)
    g.dW3.addInPlace(ws.dW3tmp)
    transposeInto(p.W1, ws.W1T)
    matmulInto(ws.dh1, ws.W1T, ws.da2)
    transposeInto(p.W3, ws.W3T)
    matmulInto(ws.dh2, ws.W3T, ws.dW3out)
    ws.da2.addInPlace(ws.dW3out)
    rmsnormBackwardInto(ws.da2, c.residual1, p.ln2, c.invRms2, ws.dres1b, ws.dlnTmp)
    g.dln2.addInPlace(ws.dlnTmp)

    // 5. 注意力反向
    ws.dres2.copyInto(ws.dres1total)
    ws.dres1total.addInPlace(ws.dres1b)
    ws.dres1total.copyInto(ws.dattnOut)
    transposeInto(c.attn, ws.attnT)
    matmulInto(ws.attnT, ws.dattnOut, ws.dV)
    transposeInto(c.v, ws.vT)
    matmulInto(ws.dattnOut, ws.vT, ws.dattn)
    softmaxRowsBackwardInto(c.attn, ws.dattn, ws.dscores)
    for (i in 0..T) {
        for (j in (i + 1)..T) { ws.dscores.set(i, j, 0.0) }
    }
    let invSqrtD: Float32 = 1.0 / sqrt(Float32(D))
    matmulInto(ws.dscores, c.kRot, ws.dQrot)
    ws.dQrot.scaleInPlace(invSqrtD)
    transposeInto(ws.dscores, ws.dscoresT)
    matmulInto(ws.dscoresT, c.qRot, ws.dKrot)
    ws.dKrot.scaleInPlace(invSqrtD)
    ropeBackwardInto(ws.dQrot, ws.dQ)
    ropeBackwardInto(ws.dKrot, ws.dK)
    transposeInto(c.a1, ws.a1T)
    matmulInto(ws.a1T, ws.dQ, ws.dWqtmp)
    g.dWq.addInPlace(ws.dWqtmp)
    matmulInto(ws.a1T, ws.dK, ws.dWktmp)
    g.dWk.addInPlace(ws.dWktmp)
    matmulInto(ws.a1T, ws.dV, ws.dWvtmp)
    g.dWv.addInPlace(ws.dWvtmp)
    transposeInto(p.Wq, ws.WqT)
    matmulInto(ws.dQ, ws.WqT, ws.da1)
    transposeInto(p.Wk, ws.WkT)
    matmulInto(ws.dK, ws.WkT, ws.dWkout)
    ws.da1.addInPlace(ws.dWkout)
    transposeInto(p.Wv, ws.WvT)
    matmulInto(ws.dV, ws.WvT, ws.dWvout)
    ws.da1.addInPlace(ws.dWvout)
    rmsnormBackwardInto(ws.da1, c.x, p.ln1, c.invRms1, ws.dx, ws.dlnTmp)
    g.dln1.addInPlace(ws.dlnTmp)
    // x 同时经残差直连进入 residual1
    ws.dx.addInPlace(ws.dres1total)

    // 6. 嵌入查表梯度
    for (t in 0..T) {
        let id = tokens[t]
        for (d in 0..D) { g.dE.set(id, d, g.dE.get(id, d) + ws.dx.get(t, d)) }
    }
    return loss
}

// 兼容包装：独立分配 Workspace（供 gradcheck 单次调用）
func backward(p: Params, g: Grad, tokens: Array<Int64>, targets: Array<Int64>,
              c: Cache): Float32 {
    let ws = Workspace(p.E.rows)
    return backwardInto(p, g, tokens, targets, c, ws)
}

// 用 AdamW 更新参数
func adamStep(p: Params, g: Grad, s: AdamState, lr: Float32, beta1: Float32,
              beta2: Float32, eps: Float32, wd: Float32, step: Int64): Unit {
    let bc1: Float32 = 1.0 - Float32(pow(Float64(beta1), Float64(step)))
    let bc2: Float32 = 1.0 - Float32(pow(Float64(beta2), Float64(step)))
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

func updateMat(param: Mat, grad: Mat, m: Mat, v: Mat, lr: Float32,
               beta1: Float32, beta2: Float32, eps: Float32, wd: Float32,
               bc1: Float32, bc2: Float32): Unit {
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
