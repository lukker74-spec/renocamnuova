package com.reno14.freshcam

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.max
import kotlin.math.roundToInt

/**
 * Esecutore TFLite per QuickSRNetMedium (pl_f28b5.tflite: [1, 128, 128, 3] -> [1, 512, 512, 3], FLOAT32 0..1)
 * con fusione adattiva in base allo zoom:
 * - 1x (< 2.0x): intervento leggero (~22%) per aggiungere micro-dettaglio senza rovinare la risoluzione nativa.
 * - Zoom medio (2.0x..4.9x): intervento medio (~42%).
 * - Zoom spinto (5.0x..9.9x): intervento forte (~68%).
 * - Zoom estremo (>= 10.0x): intervento massimo (~85%).
 */
class TfliteSuperResRunner(
    private val context: Context,
    private val modelAsset: String = "pl_f28b5.tflite"
) {
    companion object {
        private const val TAG = "Reno14TfliteSR"
    }

    private data class LoadedModel(
        val assetName: String,
        val interpreter: Interpreter,
        val inH: Int,
        val inW: Int,
        val outH: Int,
        val outW: Int,
        val inputDataType: DataType,
        val outputDataType: DataType,
        val inScale: Float,
        val inZeroPoint: Int,
        val outScale: Float,
        val outZeroPoint: Int
    )

    @Volatile
    private var loadedModel: LoadedModel? = null

    @Volatile
    private var checked = false

    @Volatile
    private var lastError: String = ""

    private val lock = Any()

    fun getLastErrorSummary(): String = lastError

    private fun assetExists(name: String): Boolean {
        return try {
            val rootAssets = context.assets.list("") ?: emptyArray()
            if (rootAssets.contains(name)) return true
            context.assets.open(name).use { true }
        } catch (_: Throwable) {
            false
        }
    }

    private fun mapAssetToBuffer(name: String): MappedByteBuffer? {
        try {
            context.assets.openFd(name).use { afd ->
                FileInputStream(afd.fileDescriptor).channel.use { ch ->
                    return ch.map(FileChannel.MapMode.READ_ONLY, afd.startOffset, afd.declaredLength)
                }
            }
        } catch (_: Throwable) {
        }

        return try {
            val cacheDir = File(context.cacheDir, "sr_models").apply { mkdirs() }
            val cachedFile = File(cacheDir, name)
            if (!cachedFile.exists() || cachedFile.length() < 64L) {
                context.assets.open(name).use { input ->
                    FileOutputStream(cachedFile).use { output ->
                        val buf = ByteArray(65536)
                        while (true) {
                            val read = input.read(buf)
                            if (read <= 0) break
                            output.write(buf, 0, read)
                        }
                        output.flush()
                    }
                }
            }
            if (!cachedFile.exists() || cachedFile.length() < 64L) {
                lastError = "$name:file_vuoto"
                return null
            }
            FileInputStream(cachedFile).channel.use { ch ->
                ch.map(FileChannel.MapMode.READ_ONLY, 0L, cachedFile.length())
            }
        } catch (t: Throwable) {
            lastError = "$name:${t.javaClass.simpleName}"
            Log.w(TAG, "Impossibile mappare $name: ${t.message}")
            null
        }
    }

    private fun getOrLoadModel(): LoadedModel? {
        return synchronized(lock) {
            loadedModel?.let { return@synchronized it }
            if (checked) return@synchronized null
            checked = true

            if (!assetExists(modelAsset)) {
                lastError = "$modelAsset:non_presente_in_apk"
                return@synchronized null
            }
            val mapped = mapAssetToBuffer(modelAsset) ?: return@synchronized null
            val interpreter = try {
                val opts = Interpreter.Options().apply {
                    numThreads = 2
                    useXNNPACK = false
                }
                Interpreter(mapped, opts)
            } catch (t: Throwable) {
                lastError = "$modelAsset:${t.javaClass.simpleName}:${(t.message ?: "init").take(32)}"
                Log.e(TAG, "Errore init Interpreter $modelAsset", t)
                return@synchronized null
            }

            try {
                val inTensor = interpreter.getInputTensor(0)
                val outTensor = interpreter.getOutputTensor(0)
                val inShape = inTensor.shape()
                val outShape = outTensor.shape()

                val inH = if (inShape.size >= 3 && inShape[1] > 0) inShape[1] else 128
                val inW = if (inShape.size >= 3 && inShape[2] > 0) inShape[2] else 128
                val outH = if (outShape.size >= 3 && outShape[1] > 0) outShape[1] else inH * 4
                val outW = if (outShape.size >= 3 && outShape[2] > 0) outShape[2] else inW * 4

                val inQ = inTensor.quantizationParams()
                val outQ = outTensor.quantizationParams()

                val model = LoadedModel(
                    assetName = modelAsset,
                    interpreter = interpreter,
                    inH = inH,
                    inW = inW,
                    outH = outH,
                    outW = outW,
                    inputDataType = inTensor.dataType(),
                    outputDataType = outTensor.dataType(),
                    inScale = if (inQ.scale > 0f) inQ.scale else 1.0f / 255.0f,
                    inZeroPoint = inQ.zeroPoint,
                    outScale = if (outQ.scale > 0f) outQ.scale else 1.0f / 255.0f,
                    outZeroPoint = outQ.zeroPoint
                )
                loadedModel = model
                model
            } catch (t: Throwable) {
                lastError = "$modelAsset:${t.javaClass.simpleName}"
                try { interpreter.close() } catch (_: Throwable) {}
                null
            }
        }
    }

    private fun safeByte(v: Float, fallback: Int = 0): Int {
        if (!v.isFinite()) return fallback
        return v.roundToInt().coerceIn(0, 255)
    }

    private fun quantizeChannel(channel0to255: Int, model: LoadedModel): Byte {
        val normVal = channel0to255 / 255.0f
        val q = (normVal / model.inScale).roundToInt() + model.inZeroPoint
        return when (model.inputDataType) {
            DataType.UINT8 -> q.coerceIn(0, 255).toByte()
            DataType.INT8 -> q.coerceIn(-128, 127).toByte()
            else -> 0
        }
    }

    private fun dequantizeTo255(rawByte: Byte, model: LoadedModel): Int {
        val q = when (model.outputDataType) {
            DataType.UINT8 -> rawByte.toInt() and 0xFF
            DataType.INT8 -> rawByte.toInt()
            else -> rawByte.toInt() and 0xFF
        }
        val realVal = (q - model.outZeroPoint) * model.outScale
        return safeByte(realVal * 255.0f)
    }

    private fun runTile(model: LoadedModel, tileIn: Bitmap): Bitmap {
        val w = model.inW
        val h = model.inH
        val ow = model.outW
        val oh = model.outH
        val totalIn = w * h * 3
        val totalOut = ow * oh * 3

        val pixels = IntArray(w * h)
        tileIn.getPixels(pixels, 0, w, 0, 0, w, h)

        val isQuantIn = model.inputDataType == DataType.UINT8 || model.inputDataType == DataType.INT8
        val isQuantOut = model.outputDataType == DataType.UINT8 || model.outputDataType == DataType.INT8

        val inBuf = ByteBuffer.allocateDirect(totalIn * if (isQuantIn) 1 else 4)
            .order(ByteOrder.nativeOrder())

        if (isQuantIn) {
            for (p in pixels) {
                inBuf.put(quantizeChannel((p ushr 16) and 0xFF, model))
                inBuf.put(quantizeChannel((p ushr 8) and 0xFF, model))
                inBuf.put(quantizeChannel(p and 0xFF, model))
            }
        } else {
            val inv255 = 1.0f / 255.0f
            val fIn = inBuf.asFloatBuffer()
            var idx = 0
            for (p in pixels) {
                fIn.put(idx++, ((p ushr 16) and 0xFF) * inv255)
                fIn.put(idx++, ((p ushr 8) and 0xFF) * inv255)
                fIn.put(idx++, (p and 0xFF) * inv255)
            }
        }
        inBuf.rewind()

        val outBuf = ByteBuffer.allocateDirect(totalOut * if (isQuantOut) 1 else 4)
            .order(ByteOrder.nativeOrder())

        model.interpreter.run(inBuf, outBuf)
        outBuf.rewind()

        val outPx = IntArray(ow * oh)
        if (isQuantOut) {
            val outBytes = ByteArray(totalOut)
            outBuf.get(outBytes)
            var oIdx = 0
            for (i in outPx.indices) {
                val r = dequantizeTo255(outBytes[oIdx++], model)
                val g = dequantizeTo255(outBytes[oIdx++], model)
                val b = dequantizeTo255(outBytes[oIdx++], model)
                outPx[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
        } else {
            val fOut = outBuf.asFloatBuffer()
            var oIdx = 0
            for (i in outPx.indices) {
                val r = safeByte(fOut.get(oIdx++) * 255.0f)
                val g = safeByte(fOut.get(oIdx++) * 255.0f)
                val b = safeByte(fOut.get(oIdx++) * 255.0f)
                outPx[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
        }

        return Bitmap.createBitmap(ow, oh, Bitmap.Config.ARGB_8888).apply {
            setPixels(outPx, 0, ow, 0, 0, ow, oh)
        }
    }

    /**
     * Calcola la forza di intervento del modello TFLite in base allo zoom:
     * - 1x: leggero (0.22)
     * - Zoom medio: moderato (0.42)
     * - Zoom spinto: forte (0.68)
     * - Zoom estremo: massimo (0.85)
     */
    fun computeAdaptiveStrength(displayZoom: Float): Float {
        return when {
            displayZoom < 2.0f -> 0.22f
            displayZoom < 5.0f -> 0.42f
            displayZoom < 10.0f -> 0.68f
            else -> 0.85f
        }
    }

    fun enhanceBitmapAdaptive(source: Bitmap, displayZoom: Float): Pair<Bitmap?, String> {
        val model = getOrLoadModel() ?: return null to ""
        return try {
            val srcW = source.width.coerceAtLeast(1)
            val srcH = source.height.coerceAtLeast(1)

            // Risoluzione di lavoro controllata per evitare OOM su foto 12MP/50MP mantenendo i dettagli
            val maxWorkSide = if (displayZoom >= 5.0f) 2048 else 1600
            val scaleDown = max(srcW, srcH).toFloat() / maxWorkSide.toFloat()
            val workW = if (scaleDown > 1f) (srcW / scaleDown).roundToInt().coerceAtLeast(256) else srcW
            val workH = if (scaleDown > 1f) (srcH / scaleDown).roundToInt().coerceAtLeast(256) else srcH

            val workSrc = if (workW == srcW && workH == srcH) {
                source
            } else {
                Bitmap.createScaledBitmap(source, workW, workH, true)
            }

            val cols = 3
            val rows = 3
            val accR = FloatArray(workW * workH)
            val accG = FloatArray(workW * workH)
            val accB = FloatArray(workW * workH)
            val accW = FloatArray(workW * workH)

            val overlapRatio = 0.22f
            val stepX = (workW.toFloat() / cols).coerceAtLeast(1f)
            val stepY = (workH.toFloat() / rows).coerceAtLeast(1f)
            val padX = (stepX * overlapRatio).roundToInt()
            val padY = (stepY * overlapRatio).roundToInt()

            for (ry in 0 until rows) {
                for (rx in 0 until cols) {
                    val x0 = ((rx * stepX).roundToInt() - padX).coerceIn(0, workW - 1)
                    val y0 = ((ry * stepY).roundToInt() - padY).coerceIn(0, workH - 1)
                    val x1 = (((rx + 1) * stepX).roundToInt() + padX).coerceIn(x0 + 1, workW)
                    val y1 = (((ry + 1) * stepY).roundToInt() + padY).coerceIn(y0 + 1, workH)

                    val cropW = x1 - x0
                    val cropH = y1 - y0
                    val crop = Bitmap.createBitmap(workSrc, x0, y0, cropW, cropH)
                    val tileIn = Bitmap.createScaledBitmap(crop, model.inW, model.inH, true)
                    if (crop !== workSrc && !crop.isRecycled) crop.recycle()

                    val tileOut = runTile(model, tileIn)
                    if (!tileIn.isRecycled) tileIn.recycle()

                    val tileScaled = Bitmap.createScaledBitmap(tileOut, cropW, cropH, true)
                    if (!tileOut.isRecycled) tileOut.recycle()

                    val tPx = IntArray(cropW * cropH)
                    tileScaled.getPixels(tPx, 0, cropW, 0, 0, cropW, cropH)
                    if (!tileScaled.isRecycled) tileScaled.recycle()

                    val invTw = if (cropW > 1) 1.0f / (cropW - 1) else 1.0f
                    val invTh = if (cropH > 1) 1.0f / (cropH - 1) else 1.0f

                    for (ty in 0 until cropH) {
                        val oy = y0 + ty
                        val ny = (ty * invTh) * 2.0f - 1.0f
                        val wy = max(0.05f, 1.0f - ny * ny)
                        val rowDst = oy * workW
                        val rowSrc = ty * cropW

                        for (tx in 0 until cropW) {
                            val ox = x0 + tx
                            val nx = (tx * invTw) * 2.0f - 1.0f
                            val wx = max(0.05f, 1.0f - nx * nx)
                            val weight = wx * wy

                            val tp = tPx[rowSrc + tx]
                            val idx = rowDst + ox
                            accR[idx] += ((tp ushr 16) and 0xFF) * weight
                            accG[idx] += ((tp ushr 8) and 0xFF) * weight
                            accB[idx] += (tp and 0xFF) * weight
                            accW[idx] += weight
                        }
                    }
                }
            }

            if (workSrc !== source && !workSrc.isRecycled) workSrc.recycle()

            val srWorkPx = IntArray(workW * workH)
            for (i in srWorkPx.indices) {
                val wSum = accW[i]
                if (wSum > 0.0001f) {
                    val r = safeByte(accR[i] / wSum)
                    val g = safeByte(accG[i] / wSum)
                    val b = safeByte(accB[i] / wSum)
                    srWorkPx[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                }
            }

            val srWorkBmp = Bitmap.createBitmap(workW, workH, Bitmap.Config.ARGB_8888).apply {
                setPixels(srWorkPx, 0, workW, 0, 0, workW, workH)
            }

            val srFullBmp = if (workW == srcW && workH == srcH) {
                srWorkBmp
            } else {
                Bitmap.createScaledBitmap(srWorkBmp, srcW, srcH, true).also {
                    if (!srWorkBmp.isRecycled) srWorkBmp.recycle()
                }
            }

            // FIX v27: fusione intelligente che preserva i colori nativi (crominanza) a 1x-4.9x
            // trasferendo soprattutto la luminanza/dettaglio della rete neurale, e aumenta il peso su zoom spinto
            val alpha = computeAdaptiveStrength(displayZoom)
            val chromaMix = if (displayZoom < 5.0f) alpha * 0.25f else alpha * 0.70f
            val invChroma = 1.0f - chromaMix
            val outBmp = source.copy(Bitmap.Config.ARGB_8888, true)
            val basePx = IntArray(srcW * srcH)
            val srPx = IntArray(srcW * srcH)
            outBmp.getPixels(basePx, 0, srcW, 0, 0, srcW, srcH)
            srFullBmp.getPixels(srPx, 0, srcW, 0, 0, srcW, srcH)
            if (!srFullBmp.isRecycled) srFullBmp.recycle()

            for (i in basePx.indices) {
                val bp = basePx[i]
                val sp = srPx[i]
                val br = (bp ushr 16) and 0xFF
                val bg = (bp ushr 8) and 0xFF
                val bb = bp and 0xFF

                val sr = (sp ushr 16) and 0xFF
                val sg = (sp ushr 8) and 0xFF
                val sb = sp and 0xFF

                val yBase = 0.299f * br + 0.587f * bg + 0.114f * bb
                val ySr = 0.299f * sr + 0.587f * sg + 0.114f * sb
                val yDelta = (ySr - yBase) * alpha

                val mr = br * invChroma + sr * chromaMix + yDelta * (1.0f - chromaMix)
                val mg = bg * invChroma + sg * chromaMix + yDelta * (1.0f - chromaMix)
                val mb = bb * invChroma + sb * chromaMix + yDelta * (1.0f - chromaMix)

                basePx[i] = (0xFF shl 24) or (safeByte(mr) shl 16) or (safeByte(mg) shl 8) or safeByte(mb)
            }
            outBmp.setPixels(basePx, 0, srcW, 0, 0, srcW, srcH)

            val pct = (alpha * 100f).roundToInt()
            outBmp to "TFLite SR $pct%"
        } catch (t: Throwable) {
            lastError = "${model.assetName}:${t.javaClass.simpleName}:${(t.message ?: "run").take(32)}"
            Log.e(TAG, "Errore inferenza ${model.assetName}", t)
            null to ""
        }
    }

    fun close() {
        synchronized(lock) {
            try { loadedModel?.interpreter?.close() } catch (_: Throwable) {} finally { loadedModel = null }
        }
    }
}
