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
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Esecutore TFLite v28 (QuickSRNetMedium / pl_f28b5.tflite) ottimizzato per Reno 14:
 * - XNNPACK 4 thread (con fallback automatico) -> inferenza rapida senza bloccare la camera.
 * - Elaborazione a strisce a bassissimo uso RAM (~15-30 MB extra invece di 350 MB) per
 *   piena compatibilità con Tele HW+ (ExtensionMode.NIGHT).
 * - Super-Resolution Residuale (SR - Bicubic): estrae solo il dettaglio reale ricostruito
 *   dalla rete neurale e lo applica sulla foto nativa senza sfocare i 12/50MP a 1x!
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
                    numThreads = 4
                    useXNNPACK = true
                }
                Interpreter(mapped, opts)
            } catch (_: Throwable) {
                try {
                    val fallbackOpts = Interpreter.Options().apply {
                        numThreads = 3
                        useXNNPACK = false
                    }
                    Interpreter(mapped, fallbackOpts)
                } catch (t: Throwable) {
                    lastError = "$modelAsset:${t.javaClass.simpleName}:${(t.message ?: "init").take(32)}"
                    Log.e(TAG, "Errore init Interpreter $modelAsset", t)
                    return@synchronized null
                }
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

    private fun runTileLumaDelta(
        model: LoadedModel,
        tileIn: Bitmap,
        inBuf: ByteBuffer,
        outBuf: ByteBuffer
    ): FloatArray {
        val w = model.inW
        val h = model.inH
        val ow = model.outW
        val oh = model.outH
        val totalOut = ow * oh * 3

        val pixels = IntArray(w * h)
        tileIn.getPixels(pixels, 0, w, 0, 0, w, h)

        val isQuantIn = model.inputDataType == DataType.UINT8 || model.inputDataType == DataType.INT8
        val isQuantOut = model.outputDataType == DataType.UINT8 || model.outputDataType == DataType.INT8

        inBuf.clear()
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
        outBuf.clear()

        model.interpreter.run(inBuf, outBuf)
        outBuf.rewind()

        // Confronto con upscaling bilineare dello stesso tileIn per estrarre SOLO il residuo neurale puro
        val baseUp = Bitmap.createScaledBitmap(tileIn, ow, oh, true)
        val basePx = IntArray(ow * oh)
        baseUp.getPixels(basePx, 0, ow, 0, 0, ow, oh)
        if (!baseUp.isRecycled) baseUp.recycle()

        val lumaDelta = FloatArray(ow * oh)
        if (isQuantOut) {
            val outBytes = ByteArray(totalOut)
            outBuf.get(outBytes)
            var oIdx = 0
            for (i in lumaDelta.indices) {
                val r = dequantizeTo255(outBytes[oIdx++], model)
                val g = dequantizeTo255(outBytes[oIdx++], model)
                val b = dequantizeTo255(outBytes[oIdx++], model)
                val bp = basePx[i]
                val ySr = 0.299f * r + 0.587f * g + 0.114f * b
                val yBase = 0.299f * ((bp ushr 16) and 0xFF) + 0.587f * ((bp ushr 8) and 0xFF) + 0.114f * (bp and 0xFF)
                lumaDelta[i] = (ySr - yBase).coerceIn(-38f, 38f)
            }
        } else {
            val fOut = outBuf.asFloatBuffer()
            var oIdx = 0
            for (i in lumaDelta.indices) {
                val r = safeByte(fOut.get(oIdx++) * 255.0f)
                val g = safeByte(fOut.get(oIdx++) * 255.0f)
                val b = safeByte(fOut.get(oIdx++) * 255.0f)
                val bp = basePx[i]
                val ySr = 0.299f * r + 0.587f * g + 0.114f * b
                val yBase = 0.299f * ((bp ushr 16) and 0xFF) + 0.587f * ((bp ushr 8) and 0xFF) + 0.114f * (bp and 0xFF)
                lumaDelta[i] = (ySr - yBase).coerceIn(-38f, 38f)
            }
        }
        return lumaDelta
    }

    /**
     * Forza adattiva del residuo neurale TFLite in base allo zoom:
     * - 1x (< 2.0x): intervento leggero e pulito (0.45) senza sfocare la foto nativa
     * - Zoom medio (2.0x..4.9x): rinforzo dettaglio tele (0.70)
     * - Zoom spinto (5.0x..9.9x): forte ricostruzione bordi (0.95)
     * - Zoom estremo (>= 10.0x): ricostruzione massima (1.20)
     */
    fun computeAdaptiveGain(displayZoom: Float): Float {
        return when {
            displayZoom < 2.0f -> 0.45f
            displayZoom < 5.0f -> 0.70f
            displayZoom < 10.0f -> 0.95f
            else -> 1.20f
        }
    }

    fun enhanceBitmapResidual(source: Bitmap, displayZoom: Float): Pair<Bitmap?, String> {
        val model = getOrLoadModel() ?: return null to ""
        return try {
            val srcW = source.width.coerceAtLeast(1)
            val srcH = source.height.coerceAtLeast(1)

            // Griglia 3x3 su una mappa residua compatta (max 1024px) -> velocissima e bassissima RAM (~4 MB)
            val maxMapSide = if (displayZoom >= 5.0f) 1152 else 960
            val scaleDown = max(srcW, srcH).toFloat() / maxMapSide.toFloat()
            val mapW = if (scaleDown > 1f) (srcW / scaleDown).roundToInt().coerceAtLeast(256) else srcW
            val mapH = if (scaleDown > 1f) (srcH / scaleDown).roundToInt().coerceAtLeast(256) else srcH

            val workSrc = if (mapW == srcW && mapH == srcH) {
                source
            } else {
                Bitmap.createScaledBitmap(source, mapW, mapH, true)
            }

            val accDelta = FloatArray(mapW * mapH)
            val accW = FloatArray(mapW * mapH)

            val isQuantIn = model.inputDataType == DataType.UINT8 || model.inputDataType == DataType.INT8
            val isQuantOut = model.outputDataType == DataType.UINT8 || model.outputDataType == DataType.INT8
            val inBuf = ByteBuffer.allocateDirect(model.inW * model.inH * 3 * if (isQuantIn) 1 else 4)
                .order(ByteOrder.nativeOrder())
            val outBuf = ByteBuffer.allocateDirect(model.outW * model.outH * 3 * if (isQuantOut) 1 else 4)
                .order(ByteOrder.nativeOrder())

            val cols = 3
            val rows = 3
            val overlapRatio = 0.18f
            val stepX = (mapW.toFloat() / cols).coerceAtLeast(1f)
            val stepY = (mapH.toFloat() / rows).coerceAtLeast(1f)
            val padX = (stepX * overlapRatio).roundToInt()
            val padY = (stepY * overlapRatio).roundToInt()

            for (ry in 0 until rows) {
                for (rx in 0 until cols) {
                    val x0 = ((rx * stepX).roundToInt() - padX).coerceIn(0, mapW - 1)
                    val y0 = ((ry * stepY).roundToInt() - padY).coerceIn(0, mapH - 1)
                    val x1 = (((rx + 1) * stepX).roundToInt() + padX).coerceIn(x0 + 1, mapW)
                    val y1 = (((ry + 1) * stepY).roundToInt() + padY).coerceIn(y0 + 1, mapH)

                    val cropW = x1 - x0
                    val cropH = y1 - y0
                    val crop = Bitmap.createBitmap(workSrc, x0, y0, cropW, cropH)
                    val tileIn = Bitmap.createScaledBitmap(crop, model.inW, model.inH, true)
                    if (crop !== workSrc && !crop.isRecycled) crop.recycle()

                    val tileDelta = runTileLumaDelta(model, tileIn, inBuf, outBuf)
                    if (!tileIn.isRecycled) tileIn.recycle()

                    val ow = model.outW
                    val oh = model.outH
                    val invCropW = if (cropW > 1) 1.0f / (cropW - 1) else 1.0f
                    val invCropH = if (cropH > 1) 1.0f / (cropH - 1) else 1.0f

                    for (ty in 0 until cropH) {
                        val oy = y0 + ty
                        val ny = (ty * invCropH) * 2.0f - 1.0f
                        val wy = max(0.06f, 1.0f - ny * ny)
                        val sy = ((ty.toFloat() / cropH) * oh).toInt().coerceIn(0, oh - 1)
                        val rowSrc = sy * ow
                        val rowDst = oy * mapW

                        for (tx in 0 until cropW) {
                            val ox = x0 + tx
                            val nx = (tx * invCropW) * 2.0f - 1.0f
                            val wx = max(0.06f, 1.0f - nx * nx)
                            val sx = ((tx.toFloat() / cropW) * ow).toInt().coerceIn(0, ow - 1)
                            val wgt = wx * wy
                            val idx = rowDst + ox
                            accDelta[idx] += tileDelta[rowSrc + sx] * wgt
                            accW[idx] += wgt
                        }
                    }
                }
            }

            if (workSrc !== source && !workSrc.isRecycled) workSrc.recycle()

            for (i in accDelta.indices) {
                val ws = accW[i]
                accDelta[i] = if (ws > 0.0001f) accDelta[i] / ws else 0f
            }

            // Applicazione a strisce (128 righe alla volta) direttamente in-place su una copia mutabile (o source se già mutabile)
            val outBmp = if (source.isMutable && source.config == Bitmap.Config.ARGB_8888) {
                source
            } else {
                source.copy(Bitmap.Config.ARGB_8888, true)
            }

            val gain = computeAdaptiveGain(displayZoom)
            val stripH = 128
            val stripPx = IntArray(srcW * stripH)
            val scaleX = (mapW - 1).toFloat() / max(1, srcW - 1).toFloat()
            val scaleY = (mapH - 1).toFloat() / max(1, srcH - 1).toFloat()

            var yStart = 0
            while (yStart < srcH) {
                val hNow = min(stripH, srcH - yStart)
                outBmp.getPixels(stripPx, 0, srcW, 0, yStart, srcW, hNow)

                for (ly in 0 until hNow) {
                    val fy = (yStart + ly) * scaleY
                    val my0 = fy.toInt().coerceIn(0, mapH - 1)
                    val my1 = min(mapH - 1, my0 + 1)
                    val ty = fy - my0
                    val row0 = my0 * mapW
                    val row1 = my1 * mapW
                    val pxRow = ly * srcW

                    for (x in 0 until srcW) {
                        val fx = x * scaleX
                        val mx0 = fx.toInt().coerceIn(0, mapW - 1)
                        val mx1 = min(mapW - 1, mx0 + 1)
                        val tx = fx - mx0

                        val d00 = accDelta[row0 + mx0]
                        val d10 = accDelta[row0 + mx1]
                        val d01 = accDelta[row1 + mx0]
                        val d11 = accDelta[row1 + mx1]
                        val dTop = d00 + (d10 - d00) * tx
                        val dBot = d01 + (d11 - d01) * tx
                        val delta = (dTop + (dBot - dTop) * ty) * gain

                        val p = stripPx[pxRow + x]
                        val r = safeByte(((p ushr 16) and 0xFF) + delta)
                        val g = safeByte(((p ushr 8) and 0xFF) + delta)
                        val b = safeByte((p and 0xFF) + delta)
                        stripPx[pxRow + x] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                    }
                }
                outBmp.setPixels(stripPx, 0, srcW, 0, yStart, srcW, hNow)
                yStart += hNow
            }

            val pct = (gain * 100f).roundToInt()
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
