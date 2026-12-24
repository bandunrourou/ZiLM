// tensor.cj —— 最小张量运算库（二维数组，行优先 Float32）
// 仓颉标准库无张量类型，这里手写矩阵运算，供 LLM 前向/反向传播使用。
// 所有算子均提供 Into 原地输出版本，配合 Workspace 复用缓冲区，消除训练期临时分配。
import std.math.*
import std.random.*

// 二维矩阵：rows 行 cols 列，data 行优先存放
struct Mat {
    let rows: Int64
    let cols: Int64
    var data: Array<Float32>

    init(rows: Int64, cols: Int64, data: Array<Float32>) {
        this.rows = rows
        this.cols = cols
        this.data = data
    }

    // 全零矩阵
    static func zeros(rows: Int64, cols: Int64): Mat {
        return Mat(rows, cols, Array<Float32>(rows * cols, repeat: 0.0))
    }

    // 随机初始化（传入随机数生成器），scale 控制标准差
    static func randn(rows: Int64, cols: Int64, rng: Random, scale: Float32): Mat {
        let d = Array<Float32>(rows * cols, repeat: 0.0)
        let s = Float64(scale)
        for (i in 0..(rows * cols)) {
            d[i] = Float32((rng.nextFloat64() * 2.0 - 1.0) * s)
        }
        return Mat(rows, cols, d)
    }

    // 读取元素
    func get(r: Int64, c: Int64): Float32 {
        return this.data[r * this.cols + c]
    }

    // 写入元素
    func set(r: Int64, c: Int64, v: Float32): Unit {
        this.data[r * this.cols + c] = v
    }

    // 清零（原地复用）
    func zero(): Unit {
        zeroMat(this)
    }

    // 逐元素加上另一个矩阵
    func addInPlace(other: Mat): Unit {
        for (i in 0..this.data.size) {
            this.data[i] += other.data[i]
        }
    }

    // 逐元素缩放
    func scaleInPlace(s: Float32): Unit {
        for (i in 0..this.data.size) {
            this.data[i] *= s
        }
    }

    // 拷贝
    func copy(): Mat {
        return Mat(this.rows, this.cols, this.data.clone())
    }

    // 拷贝到已有矩阵（原地复用）
    func copyInto(dst: Mat): Unit {
        for (i in 0..this.data.size) { dst.data[i] = this.data[i] }
    }
}

// 原地清零
func zeroMat(m: Mat): Unit {
    for (i in 0..m.data.size) { m.data[i] = 0.0 }
}

// 矩阵乘法 C = A @ B（分配新矩阵）
func matmul(a: Mat, b: Mat): Mat {
    let c = Mat.zeros(a.rows, b.cols)
    matmulInto(a, b, c)
    return c
}

// 矩阵乘法 C = A @ B（写入已有矩阵 out，先清零；行优先连续访问 + 4 路展开）
func matmulInto(a: Mat, b: Mat, out: Mat): Unit {
    zeroMat(out)
    let ad = a.data
    let bd = b.data
    let cd = out.data
    let ac = a.cols
    let bc = b.cols
    let lim = bc - 4
    var i = 0
    while (i < a.rows) {
        let ci = i * bc
        let ai = i * ac
        var k = 0
        while (k < ac) {
            let av = ad[ai + k]
            if (av != 0.0) {
                let bk = k * bc
                var j = 0
                while (j < lim) {
                    cd[ci + j] += av * bd[bk + j]
                    cd[ci + j + 1] += av * bd[bk + j + 1]
                    cd[ci + j + 2] += av * bd[bk + j + 2]
                    cd[ci + j + 3] += av * bd[bk + j + 3]
                    j += 4
                }
                while (j < bc) {
                    cd[ci + j] += av * bd[bk + j]
                    j += 1
                }
            }
            k += 1
        }
        i += 1
    }
}

// 矩阵转置（分配新矩阵）
func transpose(a: Mat): Mat {
    let t = Mat.zeros(a.cols, a.rows)
    transposeInto(a, t)
    return t
}

// 矩阵转置（写入已有矩阵 out）
func transposeInto(a: Mat, out: Mat): Unit {
    let ad = a.data
    let od = out.data
    let ac = a.cols
    let oc = out.cols
    var i = 0
    while (i < a.rows) {
        let ai = i * ac
        var j = 0
        while (j < ac) {
            od[j * oc + i] = ad[ai + j]
            j += 1
        }
        i += 1
    }
}

// 对每一行做 softmax（数值稳定：减去行最大值）
func softmaxRows(a: Mat): Mat {
    let out = Mat.zeros(a.rows, a.cols)
    softmaxRowsInto(a, out)
    return out
}

func softmaxRowsInto(a: Mat, out: Mat): Unit {
    let ad = a.data
    let od = out.data
    let cols = a.cols
    var i = 0
    while (i < a.rows) {
        let base = i * cols
        var maxv = ad[base]
        var j = 1
        while (j < cols) {
            let v = ad[base + j]
            if (v > maxv) { maxv = v }
            j += 1
        }
        var sum: Float32 = 0.0
        j = 0
        while (j < cols) {
            let e = exp(ad[base + j] - maxv)
            od[base + j] = e
            sum += e
            j += 1
        }
        let inv = 1.0 / sum
        j = 0
        while (j < cols) {
            od[base + j] *= inv
            j += 1
        }
        i += 1
    }
}

// softmax 反向：对每行 dinput = p * (dout - sum(dout * p))
func softmaxRowsBackward(p: Mat, dout: Mat): Mat {
    let din = Mat.zeros(p.rows, p.cols)
    softmaxRowsBackwardInto(p, dout, din)
    return din
}

func softmaxRowsBackwardInto(p: Mat, dout: Mat, out: Mat): Unit {
    let pd = p.data
    let dd = dout.data
    let od = out.data
    let cols = p.cols
    var i = 0
    while (i < p.rows) {
        let base = i * cols
        var dot: Float32 = 0.0
        var j = 0
        while (j < cols) { dot += dd[base + j] * pd[base + j]; j += 1 }
        j = 0
        while (j < cols) { od[base + j] = pd[base + j] * (dd[base + j] - dot); j += 1 }
        i += 1
    }
}

// RMSNorm 前向：out = x / sqrt(mean(x^2)+eps) * weight
func rmsnormForward(x: Mat, weight: Mat): (Mat, Array<Float32>) {
    let out = Mat.zeros(x.rows, x.cols)
    let invRms = Array<Float32>(x.rows, repeat: 0.0)
    rmsnormForwardInto(x, weight, out, invRms)
    return (out, invRms)
}

func rmsnormForwardInto(x: Mat, weight: Mat, out: Mat, invRms: Array<Float32>): Unit {
    let eps: Float32 = 1e-6
    let xd = x.data
    let wd = weight.data
    let od = out.data
    let cols = x.cols
    let invN: Float32 = 1.0 / Float32(cols)
    var i = 0
    while (i < x.rows) {
        let base = i * cols
        var ss: Float32 = 0.0
        var j = 0
        while (j < cols) { let v = xd[base + j]; ss += v * v; j += 1 }
        let inv: Float32 = 1.0 / sqrt(ss * invN + eps)
        invRms[i] = inv
        j = 0
        while (j < cols) { od[base + j] = xd[base + j] * inv * wd[j]; j += 1 }
        i += 1
    }
}

// RMSNorm 反向：给定上游梯度 dout、原始 x、weight、invRms，写入 dx 与 dw
func rmsnormBackward(dout: Mat, x: Mat, weight: Mat, invRms: Array<Float32>): (Mat, Mat) {
    let dx = Mat.zeros(x.rows, x.cols)
    let dw = Mat.zeros(1, x.cols)
    rmsnormBackwardInto(dout, x, weight, invRms, dx, dw)
    return (dx, dw)
}

func rmsnormBackwardInto(dout: Mat, x: Mat, weight: Mat, invRms: Array<Float32>,
                         dx: Mat, dw: Mat): Unit {
    zeroMat(dw)   // 与旧版返回新矩阵语义一致：dw 为本层贡献，不可继承上次复用残留
    let dd = dout.data
    let xd = x.data
    let wd = weight.data
    let dxd = dx.data
    let dwd = dw.data
    let cols = x.cols
    let invN: Float32 = 1.0 / Float32(cols)
    var i = 0
    while (i < x.rows) {
        let base = i * cols
        let inv = invRms[i]
        var dot: Float32 = 0.0
        var j = 0
        while (j < cols) {
            dwd[j] += dd[base + j] * xd[base + j] * inv
            dot += dd[base + j] * wd[j] * xd[base + j]
            j += 1
        }
        let inv3 = inv * inv * inv
        j = 0
        while (j < cols) {
            let term1 = dd[base + j] * wd[j] * inv
            let term2 = -xd[base + j] * dot * inv3 * invN
            dxd[base + j] = term1 + term2
            j += 1
        }
        i += 1
    }
}

// ReLU 前向 / 反向
func relu(a: Mat): Mat {
    let out = a.copy()
    for (i in 0..out.data.size) { if (out.data[i] < 0.0) { out.data[i] = 0.0 } }
    return out
}

func reluBackward(a: Mat, dout: Mat): Mat {
    let din = Mat.zeros(a.rows, a.cols)
    for (i in 0..a.data.size) { if (a.data[i] > 0.0) { din.data[i] = dout.data[i] } }
    return din
}

// sigmoid（数值稳定）
func sigmoid(v: Float32): Float32 {
    if (v >= 0.0) {
        return 1.0 / (1.0 + exp(-v))
    }
    let e = exp(v)
    return e / (1.0 + e)
}

// SiLU / Swish 前向写入 out
func siluInto(a: Mat, out: Mat): Unit {
    let ad = a.data
    let od = out.data
    for (i in 0..ad.size) { od[i] = ad[i] * sigmoid(ad[i]) }
}

func silu(a: Mat): Mat {
    let out = a.copy()
    siluInto(a, out)
    return out
}

// SiLU 反向写入 out
func siluBackwardInto(a: Mat, dout: Mat, out: Mat): Unit {
    let ad = a.data
    let dd = dout.data
    let od = out.data
    for (i in 0..ad.size) {
        let s = sigmoid(ad[i])
        od[i] = dd[i] * s * (1.0 + ad[i] * (1.0 - s))
    }
}

func siluBackward(a: Mat, dout: Mat): Mat {
    let din = Mat.zeros(a.rows, a.cols)
    siluBackwardInto(a, dout, din)
    return din
}

// 逐元素相乘（分配 / 原地）
func elemMul(a: Mat, b: Mat): Mat {
    let out = Mat.zeros(a.rows, a.cols)
    elemMulInto(a, b, out)
    return out
}

func elemMulInto(a: Mat, b: Mat, out: Mat): Unit {
    let ad = a.data
    let bd = b.data
    let od = out.data
    for (i in 0..ad.size) { od[i] = ad[i] * bd[i] }
}

// 矩阵每个元素加标量
func addScalar(a: Mat, s: Float32): Mat {
    let out = a.copy()
    for (i in 0..out.data.size) { out.data[i] += s }
    return out
}
