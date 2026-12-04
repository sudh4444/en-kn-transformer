package com.kntrans.app

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import org.json.JSONObject
import java.io.File
import java.nio.FloatBuffer
import java.nio.LongBuffer
import kotlin.math.min

/**
 * Offline English -> Kannada translator using ONNX Runtime Android with KV-cached decoding.
 */
class OnnxTranslator(context: Context) : AutoCloseable {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val encSession: OrtSession
    private val decSession: OrtSession
    private val tokenizer: SentencePieceTokenizer

    private val nDecLayers: Int
    private val nHeads: Int
    private val headDim: Int
    private val maxLen: Int
    private val padId: Int
    private val unkId: Int
    private val bosId: Int
    private val eosId: Int

    init {
        val cfgText = context.assets.open("config.json").bufferedReader(Charsets.UTF_8).use { it.readText() }
        val cfg = JSONObject(cfgText)
        val model = cfg.getJSONObject("model")
        val special = cfg.getJSONObject("special_ids")

        nDecLayers = model.getInt("n_dec_layers")
        nHeads = model.getInt("n_heads")
        headDim = model.getInt("head_dim")
        maxLen = model.getInt("max_len")
        padId = special.getInt("pad_id")
        unkId = special.getInt("unk_id")
        bosId = special.getInt("bos_id")
        eosId = special.getInt("eos_id")

        tokenizer = SentencePieceTokenizer(context, "tokenizer.json")

        val encFile = copyAssetToCache(context, "encoder.int8.onnx")
        val decFile = copyAssetToCache(context, "decoder_step.int8.onnx")

        val opts = OrtSession.SessionOptions().apply {
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            setIntraOpNumThreads(4)
        }
        encSession = env.createSession(encFile.absolutePath, opts)
        decSession = env.createSession(decFile.absolutePath, opts)
    }

    private fun copyAssetToCache(context: Context, assetName: String): File {
        val outFile = File(context.cacheDir, assetName)
        if (!outFile.exists()) {
            context.assets.open(assetName).use { input ->
                outFile.outputStream().use { output -> input.copyTo(output) }
            }
        }
        return outFile
    }

    fun translate(englishText: String): String {
        val rawIds = tokenizer.encode(englishText, addBos = false, addEos = false)
        if (rawIds.isEmpty()) return ""

        val maxSrc = maxLen - 1
        val srcLen = min(rawIds.size, maxSrc)
        val srcIds = LongArray(srcLen + 1)
        for (i in 0 until srcLen) srcIds[i] = rawIds[i].toLong()
        srcIds[srcLen] = eosId.toLong()

        val ts = srcIds.size
        val maxNewTokens = min((ts * 1.5).toInt() + 10, maxLen - 1)

        val srcTensor = OnnxTensor.createTensor(env, LongBuffer.wrap(srcIds), longArrayOf(1L, ts.toLong()))
        val encOut = srcTensor.use { encSession.run(mapOf("src_ids" to it)) }

        encOut.use { encResult ->
            val crossK = encResult.get("cross_k").get() as OnnxTensor
            val crossV = encResult.get("cross_v").get() as OnnxTensor
            val srcBias = encResult.get("src_bias").get() as OnnxTensor

            var selfK = OnnxTensor.createTensor(
                env,
                FloatBuffer.allocate(0),
                longArrayOf(nDecLayers.toLong(), 1L, nHeads.toLong(), 0L, headDim.toLong()),
            )
            var selfV = OnnxTensor.createTensor(
                env,
                FloatBuffer.allocate(0),
                longArrayOf(nDecLayers.toLong(), 1L, nHeads.toLong(), 0L, headDim.toLong()),
            )

            var curToken = bosId.toLong()
            val generated = ArrayList<Int>()

            try {
                for (t in 0 until maxNewTokens) {
                    val tokTensor = OnnxTensor.createTensor(env, LongBuffer.wrap(longArrayOf(curToken)), longArrayOf(1L, 1L))
                    val stepTensor = OnnxTensor.createTensor(env, LongBuffer.wrap(longArrayOf(t.toLong())), longArrayOf(1L))

                    val decResult = try {
                        decSession.run(
                            mapOf(
                                "token_id" to tokTensor,
                                "step" to stepTensor,
                                "self_k" to selfK,
                                "self_v" to selfV,
                                "cross_k" to crossK,
                                "cross_v" to crossV,
                                "src_bias" to srcBias,
                            ),
                        )
                    } finally {
                        tokTensor.close()
                        stepTensor.close()
                    }

                    val logitsTensor = decResult.get("logits").get() as OnnxTensor
                    val logits = (logitsTensor.value as Array<FloatArray>)[0]

                    var bestId = -1
                    var bestScore = Float.NEGATIVE_INFINITY
                    for (id in logits.indices) {
                        if (id == padId || id == unkId || id == bosId) continue
                        if (logits[id] > bestScore) {
                            bestScore = logits[id]
                            bestId = id
                        }
                    }

                    val nextSelfK = decResult.get("new_self_k").get() as OnnxTensor
                    val nextSelfV = decResult.get("new_self_v").get() as OnnxTensor

                    // Replace previous cache tensors and close old ones
                    selfK.close()
                    selfV.close()
                    selfK = nextSelfK
                    selfV = nextSelfV
                    logitsTensor.close()

                    if (bestId == -1 || bestId == eosId) break
                    generated.add(bestId)
                    curToken = bestId.toLong()
                }
            } finally {
                selfK.close()
                selfV.close()
            }

            return tokenizer.decode(generated.toIntArray())
        }
    }

    override fun close() {
        encSession.close()
        decSession.close()
    }
}
