// tensor.cj —— 最小张量运算库（二维数组，行优先 Float64）
// 仓颉标准库无张量类型，这里手写矩阵运算，供 LLM 前向/反向传播使用。
import std.math.*
import std.random.*

// 二维矩阵：rows 行 cols 列，data 行优先存放
struct Mat {
    let rows: Int64
    let cols: Int64
    var data: Array<Float64>

    init(rows: Int64, cols: Int64, data: Array<Float64>) {
        this.rows = rows
        this.cols = cols
        this.data = data
    }

    // 全零矩阵
    static func zeros(rows: Int64, cols: Int64): Mat {
        return Mat(rows, cols, Array<Float64>(rows * cols, repeat: 0.0))
    }

    // 随机初始化（传入随机数生成器），scale 控制标准差
    static func randn(rows: Int64, cols: Int64, rng: Random, scale: Float64): Mat {
        let d = Array<Float64>(rows * cols, repeat: 0.0)
        for (i in 0..(rows * cols)) {
            d[i] = (rng.nextFloat64() * 2.0 - 1.0) * scale
        }
        return Mat(rows, cols, d)
    }

    // 读取元素
    func get(r: Int64, c: Int64): Float64 {
        return this.data[r * this.cols + c]
    }

    // 写入元素
    func set(r: Int64, c: Int64, v: Float64): Unit {
        this.data[r * this.cols + c] = v
    }

    // 逐元素加上另一个矩阵
    func addInPlace(other: Mat): Unit {
        for (i in 0..this.data.size) {
            this.data[i] += other.data[i]
        }
    }

    // 逐元素缩放
    func scaleInPlace(s: Float64): Unit {
        for (i in 0..this.data.size) {
            this.data[i] *= s
        }
    }

    // 拷贝
    func copy(): Mat {
        return Mat(this.rows, this.cols, this.data.clone())
    }
}

// 矩阵乘法 C = A @ B（行优先连续访问 + 4 路循环展开）
func matmul(a: Mat, b: Mat): Mat {
    let c = Mat.zeros(a.rows, b.cols)
    let ad = a.data
    let bd = b.data
    let cd = c.data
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
    return c
}

// 矩阵转置
func transpose(a: Mat): Mat {
    let t = Mat.zeros(a.cols, a.rows)
    for (i in 0..a.rows) {
        for (j in 0..a.cols) {
            t.set(j, i, a.get(i, j))
        }
    }
    return t
}

// 对每一行做 softmax（数值稳定：减去行最大值）
func softmaxRows(a: Mat): Mat {
    let out = Mat.zeros(a.rows, a.cols)
    for (i in 0..a.rows) {
        var maxv = a.get(i, 0)
        for (j in 1..a.cols) {
            let v = a.get(i, j)
            if (v > maxv) { maxv = v }
        }
        var sum = 0.0
        for (j in 0..a.cols) {
            let e = exp(a.get(i, j) - maxv)
            out.set(i, j, e)
            sum += e
        }
        for (j in 0..a.cols) {
            out.set(i, j, out.get(i, j) / sum)
        }
    }
    return out
}

// softmax 反向：给定 softmax 输出 p 和上游梯度 dout，返回 dinput
// 对每行：dinput = p * (dout - sum(dout * p))
func softmaxRowsBackward(p: Mat, dout: Mat): Mat {
    let din = Mat.zeros(p.rows, p.cols)
    for (i in 0..p.rows) {
        var dot = 0.0
        for (j in 0..p.cols) {
            dot += dout.get(i, j) * p.get(i, j)
        }
        for (j in 0..p.cols) {
            din.set(i, j, p.get(i, j) * (dout.get(i, j) - dot))
        }
    }
    return din
}

// RMSNorm 前向：out = x / sqrt(mean(x^2)+eps) * weight
// 返回归一化后的矩阵，同时通过 out 参数给出 rms 值供反向使用
func rmsnormForward(x: Mat, weight: Mat): (Mat, Array<Float64>) {
    let out = Mat.zeros(x.rows, x.cols)
    let invRms = Array<Float64>(x.rows, repeat: 0.0)
    let eps = 1e-6
    for (i in 0..x.rows) {
        var ss = 0.0
        for (j in 0..x.cols) {
            let v = x.get(i, j)
            ss += v * v
        }
        let inv = 1.0 / sqrt(ss / Float64(x.cols) + eps)
        invRms[i] = inv
        for (j in 0..x.cols) {
            out.set(i, j, x.get(i, j) * inv * weight.get(0, j))
        }
    }
    return (out, invRms)
}

// RMSNorm 反向：给定上游梯度 dout、原始 x、weight、invRms，返回 dx 和 dweight
func rmsnormBackward(dout: Mat, x: Mat, weight: Mat, invRms: Array<Float64>): (Mat, Mat) {
    let dx = Mat.zeros(x.rows, x.cols)
    let dw = Mat.zeros(1, x.cols)
    let n = Float64(x.cols)
    // 先算 dweight = sum_i dout[i,j] * x[i,j]*inv[i]
    for (i in 0..x.rows) {
        for (j in 0..x.cols) {
            dw.data[j] += dout.get(i, j) * x.get(i, j) * invRms[i]
        }
    }
    // 再算 dx：注意 weight 项和均值项
    // y_i = x_i * inv * w  => dy/dx 包含两条路径
    for (i in 0..x.rows) {
        // sum over j of (dout_ij * w_j * x_ij)
        var dot = 0.0
        for (j in 0..x.cols) {
            dot += dout.get(i, j) * weight.get(0, j) * x.get(i, j)
        }
        let inv = invRms[i]
        let inv3 = inv * inv * inv
        for (j in 0..x.cols) {
            let w = weight.get(0, j)
            let term1 = dout.get(i, j) * w * inv
            let term2 = -x.get(i, j) * dot * inv3 / n
            dx.set(i, j, term1 + term2)
        }
    }
    return (dx, dw)
}

// ReLU 前向
func relu(a: Mat): Mat {
    let out = a.copy()
    for (i in 0..out.data.size) {
        if (out.data[i] < 0.0) { out.data[i] = 0.0 }
    }
    return out
}

// ReLU 反向
func reluBackward(a: Mat, dout: Mat): Mat {
    let din = Mat.zeros(a.rows, a.cols)
    for (i in 0..a.data.size) {
        if (a.data[i] > 0.0) { din.data[i] = dout.data[i] }
    }
    return din
}

// sigmoid（数值稳定）
func sigmoid(v: Float64): Float64 {
    if (v >= 0.0) {
        return 1.0 / (1.0 + exp(-v))
    }
    let e = exp(v)
    return e / (1.0 + e)
}

// SiLU / Swish 前向：x * sigmoid(x)
func silu(a: Mat): Mat {
    let out = a.copy()
    for (i in 0..out.data.size) {
        out.data[i] = out.data[i] * sigmoid(out.data[i])
    }
    return out
}

// SiLU 反向：sigmoid(x) * (1 + x * (1 - sigmoid(x)))
func siluBackward(a: Mat, dout: Mat): Mat {
    let din = Mat.zeros(a.rows, a.cols)
    for (i in 0..a.data.size) {
        let s = sigmoid(a.data[i])
        din.data[i] = dout.data[i] * s * (1.0 + a.data[i] * (1.0 - s))
    }
    return din
}

// 逐元素相乘
func elemMul(a: Mat, b: Mat): Mat {
    let out = Mat.zeros(a.rows, a.cols)
    for (i in 0..a.data.size) {
        out.data[i] = a.data[i] * b.data[i]
    }
    return out
}

// 矩阵每个元素加标量
func addScalar(a: Mat, s: Float64): Mat {
    let out = a.copy()
    for (i in 0..out.data.size) { out.data[i] += s }
    return out
}
