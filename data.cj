// data.cj —— 字节级分词器 + 语料读取
// 仓颉字符串迭代按 UInt8 字节进行；TinyStories 语料为纯 ASCII，
// 因此字节级分词等价于字符级分词（词表大小约 60）。
import std.fs.*
import std.collection.*

class Tokenizer {
    var stoi: Array<Int64>       // 以字节值(0..255)为索引 -> token id，-1 表示未收录
    var itos: Array<UInt8>       // token id -> 字节值
    var vocabSize: Int64

    init() {
        this.stoi = Array<Int64>(256, repeat: -1)
        this.itos = Array<UInt8>(0, repeat: 0)
        this.vocabSize = 0
    }

    // 从文本构建词表
    func build(text: String): Unit {
        // 先收集出现过的字节
        var bytes = ArrayList<UInt8>()
        for (b in text) {
            // 用线性查找去重（词表很小）
            var found = false
            for (x in bytes) { if (x == b) { found = true; break } }
            if (!found) { bytes.add(b) }
        }
        this.itos = bytes.toArray()
        this.vocabSize = Int64(this.itos.size)
        for (i in 0..this.vocabSize) {
            this.stoi[Int64(this.itos[i])] = i
        }
    }

    // 编码：字符串 -> id 数组
    func encode(s: String): Array<Int64> {
        let out = ArrayList<Int64>()
        for (b in s) {
            let id = this.stoi[Int64(b)]
            if (id >= 0) { out.add(id) }
        }
        return out.toArray()
    }

    // 解码：id 数组 -> 字符串
    func decode(ids: Array<Int64>): String {
        let bytes = Array<UInt8>(ids.size, repeat: 0)
        for (i in 0..ids.size) {
            if (ids[i] >= 0 && ids[i] < this.vocabSize) {
                bytes[i] = this.itos[ids[i]]
            }
        }
        return String.fromUtf8(bytes)
    }
}

// 读取文本文件为 String
func readTextFile(path: String): String {
    let bytes = File.readFrom(Path(path))
    return String.fromUtf8(bytes)
}
