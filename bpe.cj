// bpe.cj —— 纯仓颉字节级 BPE 分词器（训练 / 编码 / 解码 / 持久化）
// 初始词表为 256 个字节 token，按字节对出现频次迭代合并，扩展到目标词表大小。
// 不依赖任何第三方库；用开放寻址哈希表统计字节对频次。
import std.fs.*
import std.collection.*
import std.convert.*

// 简易 Int64 -> Int64 开放寻址哈希表（线性探测）
struct IntMap {
    let cap: Int64
    var keys: Array<Int64>
    var vals: Array<Int64>
    var used: Array<Bool>
    var size: Int64

    init(capacity: Int64) {
        this.cap = capacity
        this.keys = Array<Int64>(capacity, repeat: 0)
        this.vals = Array<Int64>(capacity, repeat: 0)
        this.used = Array<Bool>(capacity, repeat: false)
        this.size = 0
    }

    func hashOf(k: Int64): Int64 {
        return (k * 2654435761) % this.cap
    }

    func get(k: Int64): Int64 {
        var idx = this.hashOf(k)
        var probe: Int64 = 0
        while (probe < this.cap) {
            if (!this.used[idx]) { return -1 }
            if (this.keys[idx] == k) { return this.vals[idx] }
            idx = (idx + 1) % this.cap
            probe += 1
        }
        return -1
    }

    mut func inc(k: Int64): Unit {
        var idx = this.hashOf(k)
        var probe: Int64 = 0
        while (probe < this.cap) {
            if (!this.used[idx]) {
                this.used[idx] = true
                this.keys[idx] = k
                this.vals[idx] = 1
                this.size += 1
                return
            }
            if (this.keys[idx] == k) {
                this.vals[idx] += 1
                return
            }
            idx = (idx + 1) % this.cap
            probe += 1
        }
    }
}

// 将序列中所有的相邻对 (a, b) 替换为新 id，返回新长度（结果写入 buf）
func applyMerge(seq: Array<Int64>, n: Int64, a: Int64, b: Int64,
                nid: Int64, buf: Array<Int64>): Int64 {
    var out: Int64 = 0
    var i: Int64 = 0
    while (i < n) {
        if (i + 1 < n && seq[i] == a && seq[i + 1] == b) {
            buf[out] = nid
            out += 1
            i += 2
        } else {
            buf[out] = seq[i]
            out += 1
            i += 1
        }
    }
    return out
}

class BPE {
    let baseVocab: Int64 = 256
    var mergesA: Array<Int64>   // 第 m 条合并规则的左 token id
    var mergesB: Array<Int64>   // 第 m 条合并规则的右 token id
    var vocabSize: Int64        // 256 + mergesA.size

    init() {
        this.mergesA = Array<Int64>(0, repeat: 0)
        this.mergesB = Array<Int64>(0, repeat: 0)
        this.vocabSize = 256
    }

    // 在语料上训练 BPE 词表
    func train(text: String, targetVocab: Int64): Unit {
        var seq = Array<Int64>(text.size, repeat: 0)
        var n: Int64 = 0
        for (b in text) {
            seq[n] = Int64(b)
            n += 1
        }
        println("BPE 训练: 初始字节序列 ${n}，目标词表 ${targetVocab}")
        var buf = Array<Int64>(n, repeat: 0)
        let pairBase: Int64 = 2048

        while (this.vocabSize < targetVocab) {
            // 统计所有相邻 token 对
            var c = IntMap(524288)
            var i: Int64 = 0
            while (i + 1 < n) {
                c.inc(seq[i] * pairBase + seq[i + 1])
                i += 1
            }
            // 找频次最高的对（频次相同时取 key 较大者，保证确定性）
            var bestKey: Int64 = -1
            var bestCount: Int64 = 1
            for (idx in 0..c.cap) {
                if (c.used[idx] && c.vals[idx] > bestCount) {
                    bestCount = c.vals[idx]
                    bestKey = c.keys[idx]
                } else if (c.used[idx] && c.vals[idx] == bestCount && c.vals[idx] > 1) {
                    if (c.keys[idx] > bestKey) {
                        bestKey = c.keys[idx]
                    }
                }
            }
            if (bestKey < 0) { break }

            let a = bestKey / pairBase
            let b = bestKey % pairBase
            let nid = this.vocabSize
            let ma = ArrayList<Int64>()
            let mb = ArrayList<Int64>()
            for (x in this.mergesA) { ma.add(x) }
            for (x in this.mergesB) { mb.add(x) }
            ma.add(a)
            mb.add(b)
            this.mergesA = ma.toArray()
            this.mergesB = mb.toArray()
            this.vocabSize += 1

            n = applyMerge(seq, n, a, b, nid, buf)
            // 交换 seq 与 buf 的角色：把结果放回 seq
            let tmp = seq
            seq = buf
            buf = tmp
            if (this.vocabSize % 64 == 0 || this.vocabSize == targetVocab) {
                println("  BPE vocab=${this.vocabSize} 最近合并 (${a},${b}) 频次=${bestCount} 序列长度=${n}")
            }
        }
        println("BPE 训练完成: 词表 ${this.vocabSize}，合并规则 ${this.mergesA.size}，压缩率 ${Float64(text.size) / Float64(n)}x")
    }

    // 编码：字符串 -> BPE token id 序列
    func encode(s: String): Array<Int64> {
        var seq = Array<Int64>(s.size, repeat: 0)
        var n: Int64 = 0
        for (b in s) {
            seq[n] = Int64(b)
            n += 1
        }
        var buf = Array<Int64>(n, repeat: 0)
        for (m in 0..this.mergesA.size) {
            n = applyMerge(seq, n, this.mergesA[m], this.mergesB[m],
                           this.baseVocab + Int64(m), buf)
            let tmp = seq
            seq = buf
            buf = tmp
        }
        let out = Array<Int64>(n, repeat: 0)
        for (i in 0..n) { out[i] = seq[i] }
        return out
    }

    // 递归展开一个 token 为原始字节
    func expand(id: Int64, out: ArrayList<UInt8>): Unit {
        if (id < this.baseVocab) {
            out.add(UInt8(id))
        } else if (id < this.vocabSize) {
            let m = id - this.baseVocab
            this.expand(this.mergesA[m], out)
            this.expand(this.mergesB[m], out)
        }
    }

    // 解码：BPE token id 序列 -> 字符串
    // 语料为纯 ASCII，生成时偶发的高字节可能导致非法 UTF-8，故过滤掉 >=128 的字节。
    func decode(ids: Array<Int64>): String {
        let out = ArrayList<UInt8>()
        for (id in ids) { this.expand(id, out) }
        let clean = ArrayList<UInt8>()
        for (b in out) {
            if (b < 128) { clean.add(b) }
        }
        return String.fromUtf8(clean.toArray())
    }

    // 保存合并规则到文本文件
    func save(path: String): Unit {
        let sb = StringBuilder()
        sb.append("#BPE1 ${this.vocabSize}\n")
        for (m in 0..this.mergesA.size) {
            sb.append("${this.mergesA[m]} ${this.mergesB[m]}\n")
        }
        File.writeTo(Path(path), sb.toString().toArray())
    }

    // 从文本文件加载合并规则
    func load(path: String): Unit {
        let text = readTextFile(path)
        let lines = text.split('\n')
        let ma = ArrayList<Int64>()
        let mb = ArrayList<Int64>()
        for (line in lines) {
            if (line.size == 0) { continue }
            var isComment = false
            for (b in line) {
                if (b == 35) { isComment = true }  // '#'
                break
            }
            if (isComment) { continue }
            let parts = line.split(' ')
            if (parts.size >= 2) {
                ma.add(Int64.parse(parts[0]))
                mb.add(Int64.parse(parts[1]))
            }
        }
        this.mergesA = ma.toArray()
        this.mergesB = mb.toArray()
        this.vocabSize = this.baseVocab + Int64(this.mergesA.size)
    }
}
