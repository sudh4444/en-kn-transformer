package com.kntrans.app

import android.content.Context
import org.json.JSONObject
import java.text.Normalizer
import kotlin.math.max

/**
 * Pure-Kotlin SentencePiece Unigram tokenizer matching the exported `tokenizer.json`:
 *   - NFC normalization + control-char stripping (preserving ZWJ/ZWNJ)
 *   - `split_digits = true` (digits stay single-character tokens)
 *   - `byte_fallback = true` (unknown characters fall back to `<0xXX>` UTF-8 bytes)
 */
class SentencePieceTokenizer(context: Context, assetName: String = "tokenizer.json") {
    val padId: Int
    val unkId: Int
    val bosId: Int
    val eosId: Int

    private val pieces: Array<String>
    private val scores: FloatArray
    private val pieceToId: HashMap<String, Int>
    private val byteToId: IntArray
    private val maxPieceLen: Int

    init {
        val raw = context.assets.open(assetName).bufferedReader(Charsets.UTF_8).use { it.readText() }
        val root = JSONObject(raw)
        padId = root.getInt("pad_id")
        unkId = root.getInt("unk_id")
        bosId = root.getInt("bos_id")
        eosId = root.getInt("eos_id")

        val vocab = root.getJSONArray("vocab")
        val n = vocab.length()
        pieces = Array(n) { "" }
        scores = FloatArray(n)
        pieceToId = HashMap(n * 2)
        byteToId = IntArray(256) { unkId }

        var maxLen = 1
        for (i in 0 until n) {
            val entry = vocab.getJSONArray(i)
            val piece = entry.getString(0)
            val score = entry.getDouble(1).toFloat()
            pieces[i] = piece
            scores[i] = score
            pieceToId[piece] = i
            if (piece.length > maxLen) maxLen = piece.length

            if (piece.length == 6 && piece.startsWith("<0x") && piece.endsWith(">")) {
                val byteVal = piece.substring(3, 5).toIntOrNull(16)
                if (byteVal != null && byteVal in 0..255) {
                    byteToId[byteVal] = i
                }
            }
        }
        maxPieceLen = maxLen
    }

    fun normalize(text: String): String {
        val nfc = Normalizer.normalize(text, Normalizer.Form.NFC)
        val cleaned = buildString(nfc.length) {
            for (ch in nfc) {
                val code = ch.code
                val isBad = (code in 0x00..0x08) || code == 0x0B || code == 0x0C ||
                    (code in 0x0E..0x1F) || (code in 0x7F..0x9F) ||
                    code == 0x200B || code == 0x200E || code == 0x200F ||
                    code == 0x2028 || code == 0x2029 || code == 0xFEFF
                if (!isBad) append(ch)
            }
        }
        return cleaned.trim().replace(Regex("\\s+"), " ")
    }

    fun encode(text: String, addBos: Boolean = false, addEos: Boolean = false): IntArray {
        val norm = normalize(text)
        if (norm.isEmpty()) {
            val out = ArrayList<Int>(2)
            if (addBos) out.add(bosId)
            if (addEos) out.add(eosId)
            return out.toIntArray()
        }

        val spText = "\u2581" + norm.replace(' ', '\u2581')
        val len = spText.length
        val bestScore = FloatArray(len + 1) { Float.NEGATIVE_INFINITY }
        val backPtr = IntArray(len + 1) { -1 }
        val backId = IntArray(len + 1) { unkId }
        bestScore[0] = 0f

        for (i in 0 until len) {
            val cur = bestScore[i]
            if (cur == Float.NEGATIVE_INFINITY) continue

            val maxEnd = minOf(len, i + maxPieceLen)
            var matchedAny = false
            for (j in (i + 1)..maxEnd) {
                val sub = spText.substring(i, j)
                // split_digits=true: never merge a digit with adjacent characters
                if (sub.length > 1 && sub.any { it in '0'..'9' }) continue
                val id = pieceToId[sub] ?: continue
                if (id == padId || id == unkId || id == bosId || id == eosId) continue
                matchedAny = true
                val cand = cur + scores[id]
                if (cand > bestScore[j]) {
                    bestScore[j] = cand
                    backPtr[j] = i
                    backId[j] = id
                }
            }

            if (!matchedAny) {
                // Unknown character: step by 1 code point (surrogate-safe) with a low penalty
                val cpLen = Character.charCount(spText.codePointAt(i))
                val j = i + cpLen
                val cand = cur - 100f
                if (cand > bestScore[j]) {
                    bestScore[j] = cand
                    backPtr[j] = i
                    backId[j] = -1 // sentinel for byte fallback
                }
            }
        }

        // Backtrack
        val chunks = ArrayList<IntArray>()
        var pos = len
        while (pos > 0) {
            val prev = max(0, backPtr[pos])
            val id = backId[pos]
            if (id >= 0) {
                chunks.add(intArrayOf(id))
            } else {
                val bytes = spText.substring(prev, pos).toByteArray(Charsets.UTF_8)
                chunks.add(IntArray(bytes.size) { idx -> byteToId[bytes[idx].toInt() and 0xFF] })
            }
            pos = prev
        }
        chunks.reverse()

        val result = ArrayList<Int>(chunks.size + 2)
        if (addBos) result.add(bosId)
        for (c in chunks) {
            for (id in c) result.add(id)
        }
        if (addEos) result.add(eosId)
        return result.toIntArray()
    }

    fun decode(ids: IntArray): String {
        val byteBuf = ArrayList<Byte>()
        val sb = StringBuilder()

        fun flushBytes() {
            if (byteBuf.isNotEmpty()) {
                sb.append(String(byteBuf.toByteArray(), Charsets.UTF_8))
                byteBuf.clear()
            }
        }

        for (id in ids) {
            if (id == padId || id == unkId || id == bosId || id == eosId) continue
            if (id !in pieces.indices) continue
            val piece = pieces[id]
            if (piece.length == 6 && piece.startsWith("<0x") && piece.endsWith(">")) {
                val b = piece.substring(3, 5).toIntOrNull(16)
                if (b != null) {
                    byteBuf.add(b.toByte())
                    continue
                }
            }
            flushBytes()
            sb.append(piece)
        }
        flushBytes()
        return sb.toString().replace('\u2581', ' ').trimStart()
    }
}
