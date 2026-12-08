package com.reno14.freshcam

import android.Manifest
import android.annotation.SuppressLint
import android.content.ContentValues
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageFormat
import android.graphics.Matrix
import android.graphics.Rect
import android.graphics.YuvImage
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraExtensionCharacteristics
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.location.Location
import android.location.LocationManager
import android.net.Uri
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.os.Process
import android.provider.MediaStore
import android.util.Log
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.camera2.interop.Camera2Interop
import androidx.camera.core.Camera
import androidx.camera.core.CameraFilter
import androidx.camera.core.CameraSelector
import androidx.camera.core.FocusMeteringAction
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.SurfaceOrientedMeteringPointFactory
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.extensions.ExtensionMode
import androidx.camera.extensions.ExtensionsManager
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.video.FallbackStrategy
import androidx.camera.video.MediaStoreOutputOptions
import androidx.camera.video.Quality
import androidx.camera.video.QualitySelector
import androidx.camera.video.Recorder
import androidx.camera.video.Recording
import androidx.camera.video.VideoCapture
import androidx.camera.video.VideoRecordEvent
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.exifinterface.media.ExifInterface
import androidx.lifecycle.LifecycleOwner
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.roundToInt

class FreshCameraEngine(
    private val context: Context,
    private val lifecycleOwner: LifecycleOwner
) {
    private data class BindSignature(
        val extMode: Int?,
        val useLogical: Boolean,
        val physicalLens: LensType?,
        val shootingMode: ShootingMode,
        val captureFormat: CaptureFormat,
        val videoResolution: VideoResolution,
        val stabilizationEnabled: Boolean,
        val focusMode: FocusMode,
        val manualFocusDistance: Float,
        val isoValue: Int,
        val shutterSpeedDenom: Int,
        val jpegQuality: Int,
        val mtkVendorHdrMfnrEnabled: Boolean
    )

    private var cameraProvider: ProcessCameraProvider? = null
    private var extensionsManager: ExtensionsManager? = null
    private var imageCapture: ImageCapture? = null
    private var videoCapture: VideoCapture<Recorder>? = null
    private var activeRecording: Recording? = null
    private var camera: Camera? = null

    private var currentBindSignature: BindSignature? = null
    private var activeExtensionModeId: Int? = null
    private var isUsingPhysicalTeleCamera: Boolean = false
    private var pendingZoomAfterBind: Float? = null
    private var zoomRetryRunnables: MutableList<Runnable> = mutableListOf()
    private val isBinding = AtomicBoolean(false)

    private fun cancelZoomRetries() {
        for (r in zoomRetryRunnables) {
            mainHandler.removeCallbacks(r)
        }
        zoomRetryRunnables.clear()
    }

    private var lastPreviewView: PreviewView? = null
    private var lastBoundState: FreshCamState? = null
    private var lastOnZoomBounds: ((Float, Float) -> Unit)? = null
    private var lastOnExtensionUpdate: ((String?, String) -> Unit)? = null
    private var lastOnBanner: ((String) -> Unit)? = null

    private val mainHandler = Handler(Looper.getMainLooper())

    private val directSaveExecutor = Executors.newSingleThreadExecutor { r ->
        Thread(r, "FreshCam-DirectSave")
    }
    private val rawCaptureExecutor = Executors.newSingleThreadExecutor()
    private val backgroundProcessor = Executors.newSingleThreadExecutor { r ->
        Thread({
            Process.setThreadPriority(Process.THREAD_PRIORITY_DEFAULT)
            r.run()
        }, "FreshCam-FastBG")
    }
    private val pendingBgJobs = AtomicInteger(0)

    private val neuralEngine = NeuralSuperResEngine(context)
    private val rawCapturer = RawBurstCapturer(context)
    private val rawEngine = RawMultiFrameEngine()

    var minFocusDistanceDiopters: Float = 0f
        private set

    var currentMaxHwZoomRatio: Float = 10.0f
        private set

    private var discoveredLenses: List<PhysicalLensInfo> = emptyList()

    private val exifTagsToCopy = listOf(
        ExifInterface.TAG_MAKE,
        ExifInterface.TAG_MODEL,
        ExifInterface.TAG_DATETIME,
        ExifInterface.TAG_DATETIME_ORIGINAL,
        ExifInterface.TAG_DATETIME_DIGITIZED,
        ExifInterface.TAG_EXPOSURE_TIME,
        ExifInterface.TAG_F_NUMBER,
        ExifInterface.TAG_PHOTOGRAPHIC_SENSITIVITY,
        ExifInterface.TAG_FOCAL_LENGTH,
        ExifInterface.TAG_FOCAL_LENGTH_IN_35MM_FILM,
        ExifInterface.TAG_WHITE_BALANCE,
        ExifInterface.TAG_FLASH,
        ExifInterface.TAG_METERING_MODE,
        ExifInterface.TAG_EXPOSURE_BIAS_VALUE,
        ExifInterface.TAG_DIGITAL_ZOOM_RATIO,
        ExifInterface.TAG_APERTURE_VALUE,
        ExifInterface.TAG_SHUTTER_SPEED_VALUE
    )

    fun testCloudConnection(endpointUrl: String, apiKey: String): String {
        return neuralEngine.testCloudConnection(endpointUrl, apiKey)
    }

    fun discoverLenses(): List<PhysicalLensInfo> {
        val manager = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
        val list = mutableListOf<PhysicalLensInfo>()
        try {
            val backCandidates = mutableListOf<Pair<String, Float>>()
            for (id in manager.cameraIdList) {
                val chars = manager.getCameraCharacteristics(id)
                val facing = chars.get(CameraCharacteristics.LENS_FACING) ?: continue
                val focal = chars.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull() ?: 4.8f
                if (facing == CameraCharacteristics.LENS_FACING_FRONT) {
                    if (list.none { it.lensType == LensType.FRONT }) {
                        list.add(PhysicalLensInfo(id, LensType.FRONT, focal))
                    }
                } else if (facing == CameraCharacteristics.LENS_FACING_BACK) {
                    backCandidates.add(id to focal)
                }
            }

            val mainCam = backCandidates.firstOrNull { it.first == "0" && it.second in 3.5f..7.0f }
                ?: backCandidates.firstOrNull { it.second in 3.8f..6.8f }
                ?: backCandidates.minByOrNull { abs(it.second - 5.0f) }

            val ultraCam = backCandidates
                .filter { it.first != mainCam?.first && it.second < (mainCam?.second ?: 4.5f) - 0.8f }
                .minByOrNull { it.second }

            val teleCam = backCandidates
                .filter { it.first != mainCam?.first && it.second > (mainCam?.second ?: 5.0f) + 2.0f }
                .maxByOrNull { it.second }

            mainCam?.let { list.add(PhysicalLensInfo(it.first, LensType.MAIN_50MP, it.second)) }
            ultraCam?.let { list.add(PhysicalLensInfo(it.first, LensType.ULTRAWIDE, it.second)) }
            teleCam?.let { list.add(PhysicalLensInfo(it.first, LensType.TELE_50MP, it.second)) }
        } catch (e: Exception) {
            Log.e("Reno14FreshCam", "Errore rilevamento fotocamere", e)
        }
        discoveredLenses = list
        return list
    }

    fun inspectSensorCapabilities(): String {
        val manager = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
        if (discoveredLenses.isEmpty()) discoverLenses()

        fun inspectLens(label: String, lensType: LensType): String {
            val info = discoveredLenses.firstOrNull { it.lensType == lensType } ?: return "$label: N/D"
            return try {
                val chars = manager.getCameraCharacteristics(info.cameraId)
                val map = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
                val stdMax = map?.getOutputSizes(ImageFormat.JPEG)
                    ?.maxByOrNull { it.width.toLong() * it.height.toLong() }

                var hiResMax = stdMax
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                    val maxMap = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP_MAXIMUM_RESOLUTION)
                    val maxJpeg = maxMap?.getOutputSizes(ImageFormat.JPEG)
                        ?.maxByOrNull { it.width.toLong() * it.height.toLong() }
                    if (maxJpeg != null && (hiResMax == null || maxJpeg.width.toLong() * maxJpeg.height > hiResMax.width.toLong() * hiResMax.height)) {
                        hiResMax = maxJpeg
                    }
                }

                val caps = chars.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES) ?: IntArray(0)
                val hasRawCap = caps.contains(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES_RAW)
                val rawMax = map?.getOutputSizes(ImageFormat.RAW_SENSOR)
                    ?.maxByOrNull { it.width.toLong() * it.height.toLong() }

                val mpStd = stdMax?.let { ((it.width.toLong() * it.height) / 1_000_000.0).roundToInt() } ?: 0
                val mpHi = hiResMax?.let { ((it.width.toLong() * it.height) / 1_000_000.0).roundToInt() } ?: mpStd
                val mpText = if (mpHi > mpStd) "${mpStd}MP(max ${mpHi}MP)" else "${mpStd}MP"
                val rawText = if (hasRawCap && rawMax != null) "RAW SI" else "RAW NO"
                "$label(ID${info.cameraId}): $mpText · $rawText"
            } catch (_: Throwable) {
                "$label: errore"
            }
        }

        val mainRep = inspectLens("1x", LensType.MAIN_50MP)
        val teleRep = inspectLens("Tele", LensType.TELE_50MP)
        return "$mainRep | $teleRep"
    }

    fun inspectVendorTags(): String {
        val manager = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
        val interesting = listOf("oppo", "oplus", "hdr", "mfnr", "night", "tele", "sat", "super", "mtk", "ais", "zsl")
        val found = LinkedHashSet<String>()
        try {
            val idsToScan = listOfNotNull(
                "0",
                cameraIdForLens(LensType.TELE_50MP)
            ).distinct()
            for (id in idsToScan) {
                val chars = try { manager.getCameraCharacteristics(id) } catch (_: Throwable) { continue }
                val reqKeys = try { chars.availableCaptureRequestKeys } catch (_: Throwable) { emptyList() }
                for (k in reqKeys) {
                    val name = k.name ?: continue
                    if (name.startsWith("android.")) continue
                    val low = name.lowercase(Locale.US)
                    if (interesting.any { low.contains(it) }) {
                        found.add("ID$id:$name")
                    }
                }
            }
        } catch (_: Throwable) {
        }
        return if (found.isEmpty()) {
            "Nessun vendor tag non-Android esposto su ID0/ID4"
        } else {
            val preview = found.take(8).joinToString(" · ")
            "Trovati ${found.size}: $preview"
        }
    }

    @SuppressLint("UnsafeOptInUsageError")
    private fun injectMtkVendorTags(cExt: Camera2Interop.Extender<ImageCapture>, cameraId: String) {
        try {
            val manager = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
            val chars = manager.getCameraCharacteristics(cameraId)
            val availableKeys = chars.availableCaptureRequestKeys

            fun tryApplyTag(tagName: String, intVal: Int) {
                val matched = availableKeys.firstOrNull { it.name == tagName } ?: return
                try {
                    @Suppress("UNCHECKED_CAST")
                    val typedKey = matched as CaptureRequest.Key<Any>
                    cExt.setCaptureRequestOption(typedKey, Integer.valueOf(intVal))
                } catch (t: Throwable) {
                    Log.w("Reno14FreshCam", "MTK tag $tagName su ID$cameraId saltato in sicurezza: ${t.message}")
                }
            }

            // v37: Iniezione sicura e non bloccante dei vendor tags MediaTek su ID0 e Tele
            tryApplyTag("com.mediatek.hdrfeature.hdrMode", 2)
            tryApplyTag("com.mediatek.hdrfeature.SessionParamhdrMode", 2)
            tryApplyTag("com.mediatek.mfnrfeature.mfbmode", 1)
            tryApplyTag("com.mediatek.mfnrfeature.aismode", 1)
            tryApplyTag("com.mediatek.mfnrfeature.dozipwithbss", 1)
        } catch (t: Throwable) {
            Log.w("Reno14FreshCam", "Iniezione MTK vendor tags su ID$cameraId ignorata: ${t.message}")
        }
    }

    private fun cameraIdForLens(lensType: LensType): String? {
        if (discoveredLenses.isEmpty()) discoverLenses()
        return discoveredLenses.firstOrNull { it.lensType == lensType }?.cameraId
    }

    @SuppressLint("RestrictedApi", "UnsafeOptInUsageError")
    private fun selectorForLens(lensType: LensType): CameraSelector {
        if (lensType == LensType.FRONT) return CameraSelector.DEFAULT_FRONT_CAMERA
        val target = discoveredLenses.firstOrNull { it.lensType == lensType }
        if (target != null) {
            return CameraSelector.Builder()
                .addCameraFilter(CameraFilter { infos ->
                    val filtered = infos.filter { Camera2CameraInfo.from(it).cameraId == target.cameraId }
                    filtered.ifEmpty { infos }
                })
                .build()
        }
        return CameraSelector.DEFAULT_BACK_CAMERA
    }

    private fun buildDeepExtensionsReport(extMgr: ExtensionsManager): String {
        fun probeCx(label: String, sel: CameraSelector): String {
            val found = mutableListOf<String>()
            if (extMgr.isExtensionAvailable(sel, ExtensionMode.HDR)) found.add("HDR")
            if (extMgr.isExtensionAvailable(sel, ExtensionMode.NIGHT)) found.add("Notte")
            if (extMgr.isExtensionAvailable(sel, ExtensionMode.AUTO)) found.add("Auto")
            if (extMgr.isExtensionAvailable(sel, ExtensionMode.BOKEH)) found.add("Bokeh")
            return "$label: " + if (found.isEmpty()) "Nessuna" else found.joinToString("/")
        }

        val logicalStr = probeCx("Logica", CameraSelector.DEFAULT_BACK_CAMERA)
        val teleStr = probeCx("Tele", selectorForLens(LensType.TELE_50MP))

        var c2Extra = ""
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            try {
                val mgr = context.getSystemService(Context.CAMERA_SERVICE) as CameraManager
                val c2Found = mutableListOf<String>()
                for (id in mgr.cameraIdList) {
                    val chars = mgr.getCameraCharacteristics(id)
                    if (chars.get(CameraCharacteristics.LENS_FACING) != CameraCharacteristics.LENS_FACING_BACK) continue
                    val extChars = mgr.getCameraExtensionCharacteristics(id)
                    val modes = extChars.supportedExtensions
                    if (modes.isNotEmpty()) {
                        val names = modes.map { m ->
                            when (m) {
                                CameraExtensionCharacteristics.EXTENSION_AUTOMATIC -> "Auto"
                                CameraExtensionCharacteristics.EXTENSION_HDR -> "HDR"
                                CameraExtensionCharacteristics.EXTENSION_NIGHT -> "Notte"
                                CameraExtensionCharacteristics.EXTENSION_BOKEH -> "Bokeh"
                                CameraExtensionCharacteristics.EXTENSION_FACE_RETOUCH -> "Face"
                                else -> "#$m"
                            }
                        }
                        c2Found.add("ID$id[${names.joinToString(",")}]")
                    }
                }
                if (c2Found.isNotEmpty()) {
                    c2Extra = " | C2: ${c2Found.joinToString(" ")}"
                }
            } catch (_: Throwable) {
            }
        }
        return "$logicalStr · $teleStr$c2Extra"
    }

    /**
     * v24: Usa l'estensione hardware NIGHT di Oppo (l'unica multi-frame esposta sulla camera logica ID0)
     * come potenziatore hardware dedicato al Teleobiettivo (>= 3.5x) sia in modalità Tele HW+ sia in Foto
     * quando "Tele HW+" è attivo!
     */
    private fun pickDesiredExtensionMode(state: FreshCamState, extMgr: ExtensionsManager, targetSelector: CameraSelector): Pair<Int, String>? {
        if (state.shootingMode == ShootingMode.VIDEO) return null
        if (state.captureFormat != CaptureFormat.NORMAL) return null
        if (state.activeLens == LensType.FRONT) return null
        // FIX v26: se l'utente ha acceso esplicitamente Flash ON o Torcia, diamo priorità al flash
        // evitando ExtensionMode.NIGHT che su ColorOS/Oppo forza FLASH_MODE_OFF silenziosamente.
        if (state.flashMode == FlashMode.ON || state.flashMode == FlashMode.TORCH) return null

        // FIX v31: ExtensionMode.NIGHT isolata ESCLUSIVAMENTE nella modalità dedicata TELE_HW su ID0.
        // In modalità FOTO normale non aggancia mai estensioni durante lo zoom (zero blocchi HAL!).
        val candidates: List<Pair<Int, String>> = when {
            state.shootingMode == ShootingMode.TELE_HW -> listOf(
                ExtensionMode.NIGHT to "HW Notte (ID0)"
            )
            state.shootingMode == ShootingMode.PORTRAIT -> listOf(
                ExtensionMode.BOKEH to "HW Bokeh",
                ExtensionMode.HDR to "HW HDR",
                ExtensionMode.AUTO to "HW Auto"
            )
            else -> emptyList()
        }

        for (pair in candidates) {
            try {
                if (extMgr.isExtensionAvailable(targetSelector, pair.first)) {
                    return pair
                }
            } catch (_: Throwable) {
            }
        }
        return null
    }

    @SuppressLint("RestrictedApi", "UnsafeOptInUsageError")
    fun bind(
        previewView: PreviewView,
        state: FreshCamState,
        forceRebind: Boolean = false,
        onZoomBounds: (minZ: Float, maxZ: Float) -> Unit,
        onExtensionUpdate: (activeExt: String?, report: String) -> Unit,
        onBanner: (String) -> Unit
    ) {
        lastPreviewView = previewView
        lastBoundState = state
        lastOnZoomBounds = onZoomBounds
        lastOnExtensionUpdate = onExtensionUpdate
        lastOnBanner = onBanner

        if (discoveredLenses.isEmpty()) discoverLenses()

        val future = ProcessCameraProvider.getInstance(context)
        future.addListener({
            try {
                val provider = future.get()
                cameraProvider = provider

                val extMgr = extensionsManager
                if (extMgr == null) {
                    val extFuture = ExtensionsManager.getInstanceAsync(context, provider)
                    extFuture.addListener({
                        val mgr = try { extFuture.get() } catch (_: Throwable) { null }
                        extensionsManager = mgr
                        bindInternal(provider, mgr, previewView, state, forceRebind, onZoomBounds, onExtensionUpdate, onBanner)
                    }, ContextCompat.getMainExecutor(context))
                } else {
                    bindInternal(provider, extMgr, previewView, state, forceRebind, onZoomBounds, onExtensionUpdate, onBanner)
                }
            } catch (e: Exception) {
                Log.e("Reno14FreshCam", "Errore inizializzazione CameraProvider", e)
                onBanner("Attivazione ${state.activeLens.label}")
            }
        }, ContextCompat.getMainExecutor(context))
    }

    private fun rebindLastPreview(forceRebind: Boolean = true, onReady: (() -> Unit)? = null) {
        val pv = lastPreviewView
        val st = lastBoundState
        val zb = lastOnZoomBounds
        val eu = lastOnExtensionUpdate
        val bn = lastOnBanner
        val provider = cameraProvider
        if (pv != null && st != null && zb != null && eu != null && bn != null && provider != null) {
            ContextCompat.getMainExecutor(context).execute {
                bindInternal(provider, extensionsManager, pv, st, forceRebind, zb, eu, bn)
                onReady?.invoke()
            }
        } else {
            onReady?.invoke()
        }
    }

    @SuppressLint("RestrictedApi", "UnsafeOptInUsageError")
    private fun bindInternal(
        provider: ProcessCameraProvider,
        extMgr: ExtensionsManager?,
        previewView: PreviewView,
        state: FreshCamState,
        forceRebind: Boolean,
        onZoomBounds: (minZ: Float, maxZ: Float) -> Unit,
        onExtensionUpdate: (activeExt: String?, report: String) -> Unit,
        onBanner: (String) -> Unit
    ) {
        try {
            val physicalSelector = selectorForLens(state.activeLens)
            // FIX v31 ZOOM: usa SEMPRE la camera logica ID0 (DEFAULT_BACK_CAMERA) in modalità normale
            // (Foto, Video, Ritratto, Tele HW+) per avere zoom continuo 0.6x..120x senza salti tra ID0 e ID4.
            // Usa la lente fisica diretta (es. Tele ID4) solo in formato PRO o RAW manuale.
            val useLogicalBack = state.activeLens != LensType.FRONT && state.captureFormat == CaptureFormat.NORMAL
            val useLogicalForExt = useLogicalBack
            val activeBackSelector = if (useLogicalBack) CameraSelector.DEFAULT_BACK_CAMERA else physicalSelector
            val extCandidateSelector = activeBackSelector

            val report = if (extMgr != null) buildDeepExtensionsReport(extMgr) else "Estensioni HW non rilevate"
            val desiredExt = if (extMgr != null) pickDesiredExtensionMode(state, extMgr, extCandidateSelector) else null

            val newSig = BindSignature(
                extMode = desiredExt?.first,
                useLogical = useLogicalBack,
                physicalLens = if (useLogicalBack) null else state.activeLens,
                shootingMode = state.shootingMode,
                captureFormat = state.captureFormat,
                videoResolution = state.videoResolution,
                stabilizationEnabled = state.stabilizationEnabled,
                focusMode = state.focusMode,
                manualFocusDistance = if (state.focusMode == FocusMode.MANUAL) state.manualFocusDistance else 0.5f,
                isoValue = if (state.captureFormat == CaptureFormat.PRO) state.isoValue else 0,
                shutterSpeedDenom = if (state.captureFormat == CaptureFormat.PRO) state.shutterSpeedDenom else 0,
                jpegQuality = state.jpegQuality,
                mtkVendorHdrMfnrEnabled = state.mtkVendorHdrMfnrEnabled
            )

            if (!forceRebind && camera != null && currentBindSignature == newSig) {
                val targetZoom = if (useLogicalBack) {
                    state.displayZoom.coerceAtLeast(0.6f)
                } else {
                    state.lensZoomRatio
                }
                setZoom(targetZoom)
                return
            }

            isBinding.set(true)
            var activeExtLabel: String? = null
            var boundExtMode: Int? = null
            var bound: Camera? = null

            if (extMgr != null && desiredExt != null) {
                try {
                    val extSelector = extMgr.getExtensionEnabledCameraSelector(extCandidateSelector, desiredExt.first)
                    val previewExt = Preview.Builder().build().also { it.setSurfaceProvider(previewView.surfaceProvider) }
                    // FIX v24: Configurazione pulita e CTS-compatibile per ColorOS ExtensionMode.NIGHT
                    // (niente CAPTURE_MODE_MAXIMIZE_QUALITY né Flash Auto che bloccano il pre-capture Oppo)
                    val capExt = ImageCapture.Builder()
                        .setJpegQuality(state.jpegQuality.coerceIn(85, 100))
                        .setFlashMode(ImageCapture.FLASH_MODE_OFF)
                        .build()

                    provider.unbindAll()
                    bound = provider.bindToLifecycle(lifecycleOwner, extSelector, previewExt, capExt)
                    imageCapture = capExt
                    activeExtLabel = desiredExt.second
                    boundExtMode = desiredExt.first
                } catch (e: Throwable) {
                    Log.w("Reno14FreshCam", "Estensione HW ${desiredExt.second} rifiutata: ${e.message}")
                    activeExtLabel = null
                    boundExtMode = null
                    bound = null
                }
            }

            if (bound == null) {
                val previewBuilder = Preview.Builder()
                val resSelector = ResolutionSelector.Builder()
                    .setResolutionStrategy(ResolutionStrategy.HIGHEST_AVAILABLE_STRATEGY)
                    .build()

                val captureBuilder = ImageCapture.Builder()
                    .setResolutionSelector(resSelector)
                    .setJpegQuality(state.jpegQuality.coerceIn(85, 100))
                    .setCaptureMode(ImageCapture.CAPTURE_MODE_MAXIMIZE_QUALITY)

                val pExt = Camera2Interop.Extender(previewBuilder)
                val cExt = Camera2Interop.Extender(captureBuilder)

                val nrMode = if (state.captureFormat == CaptureFormat.RAW) {
                    CaptureRequest.NOISE_REDUCTION_MODE_FAST
                } else {
                    CaptureRequest.NOISE_REDUCTION_MODE_HIGH_QUALITY
                }
                val edgeMode = if (state.captureFormat == CaptureFormat.RAW) {
                    CaptureRequest.EDGE_MODE_FAST
                } else {
                    CaptureRequest.EDGE_MODE_HIGH_QUALITY
                }

                pExt.setCaptureRequestOption(CaptureRequest.NOISE_REDUCTION_MODE, nrMode)
                pExt.setCaptureRequestOption(CaptureRequest.EDGE_MODE, edgeMode)
                cExt.setCaptureRequestOption(CaptureRequest.NOISE_REDUCTION_MODE, nrMode)
                cExt.setCaptureRequestOption(CaptureRequest.EDGE_MODE, edgeMode)
                cExt.setCaptureRequestOption(CaptureRequest.COLOR_CORRECTION_ABERRATION_MODE, CaptureRequest.COLOR_CORRECTION_ABERRATION_MODE_HIGH_QUALITY)
                cExt.setCaptureRequestOption(CaptureRequest.SHADING_MODE, CaptureRequest.SHADING_MODE_HIGH_QUALITY)
                cExt.setCaptureRequestOption(CaptureRequest.TONEMAP_MODE, CaptureRequest.TONEMAP_MODE_HIGH_QUALITY)

                // v35: Iniezione vendor tags MediaTek (HDR + MFNR + AIS + SessionParam + BSS) su ID0 e Tele
                if (state.mtkVendorHdrMfnrEnabled && state.activeLens != LensType.FRONT && state.captureFormat == CaptureFormat.NORMAL) {
                    val targetCamId = when {
                        useLogicalBack && state.displayZoom >= 3.45f -> cameraIdForLens(LensType.TELE_50MP) ?: "0"
                        useLogicalBack -> "0"
                        else -> cameraIdForLens(state.activeLens) ?: "0"
                    }
                    injectMtkVendorTags(cExt, "0")
                    if (targetCamId != "0") {
                        injectMtkVendorTags(cExt, targetCamId)
                    }
                }

                val oisMode = if (state.stabilizationEnabled) {
                    CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE_ON
                } else {
                    CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE_OFF
                }
                val videoStabMode = if (state.stabilizationEnabled && state.shootingMode == ShootingMode.VIDEO) {
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                        CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_PREVIEW_STABILIZATION
                    } else {
                        CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_ON
                    }
                } else {
                    CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_OFF
                }

                pExt.setCaptureRequestOption(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE, oisMode)
                cExt.setCaptureRequestOption(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE, oisMode)
                pExt.setCaptureRequestOption(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE, videoStabMode)
                cExt.setCaptureRequestOption(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE, CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_OFF)

                if (state.captureFormat == CaptureFormat.PRO) {
                    val expNs = 1_000_000_000L / state.shutterSpeedDenom.coerceAtLeast(1)
                    pExt.setCaptureRequestOption(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
                    pExt.setCaptureRequestOption(CaptureRequest.SENSOR_SENSITIVITY, state.isoValue)
                    pExt.setCaptureRequestOption(CaptureRequest.SENSOR_EXPOSURE_TIME, expNs)
                    cExt.setCaptureRequestOption(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF)
                    cExt.setCaptureRequestOption(CaptureRequest.SENSOR_SENSITIVITY, state.isoValue)
                    cExt.setCaptureRequestOption(CaptureRequest.SENSOR_EXPOSURE_TIME, expNs)
                }

                when (state.focusMode) {
                    FocusMode.AUTO, FocusMode.AI_LOCK -> {
                        val afMode = if (state.shootingMode == ShootingMode.VIDEO) {
                            CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO
                        } else {
                            CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE
                        }
                        pExt.setCaptureRequestOption(CaptureRequest.CONTROL_AF_MODE, afMode)
                    }
                    FocusMode.MANUAL -> {
                        pExt.setCaptureRequestOption(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF)
                        val diopters = (1.0f - state.manualFocusDistance) * minFocusDistanceDiopters
                        pExt.setCaptureRequestOption(CaptureRequest.LENS_FOCUS_DISTANCE, diopters)
                        cExt.setCaptureRequestOption(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_OFF)
                        cExt.setCaptureRequestOption(CaptureRequest.LENS_FOCUS_DISTANCE, diopters)
                    }
                }

                applyFlashBuilder(captureBuilder, state.flashMode)

                val preview = previewBuilder.build().also { it.setSurfaceProvider(previewView.surfaceProvider) }
                imageCapture = captureBuilder.build()

                val targetQuality = when (state.videoResolution) {
                    VideoResolution.UHD_4K -> Quality.UHD
                    VideoResolution.FHD_1080P -> Quality.FHD
                    VideoResolution.HD_720P -> Quality.HD
                }
                val qualitySelector = QualitySelector.from(
                    targetQuality,
                    FallbackStrategy.lowerQualityOrHigherThan(targetQuality)
                )
                val recorder = Recorder.Builder().setQualitySelector(qualitySelector).build()
                val vBuilder = VideoCapture.Builder(recorder)
                val vExt = Camera2Interop.Extender(vBuilder)
                vExt.setCaptureRequestOption(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE, oisMode)
                vExt.setCaptureRequestOption(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE, videoStabMode)
                vExt.setCaptureRequestOption(CaptureRequest.NOISE_REDUCTION_MODE, CaptureRequest.NOISE_REDUCTION_MODE_HIGH_QUALITY)
                videoCapture = vBuilder.build()

                provider.unbindAll()
                bound = if (state.shootingMode == ShootingMode.VIDEO) {
                    provider.bindToLifecycle(lifecycleOwner, activeBackSelector, preview, videoCapture)
                } else {
                    provider.bindToLifecycle(lifecycleOwner, activeBackSelector, preview, imageCapture)
                }
            }

            camera = bound
            activeExtensionModeId = boundExtMode
            val hasPhysicalTeleId = discoveredLenses.any { it.lensType == LensType.TELE_50MP }
            isUsingPhysicalTeleCamera = (!useLogicalBack && boundExtMode == null && state.activeLens == LensType.TELE_50MP && hasPhysicalTeleId)
            currentBindSignature = newSig.copy(extMode = boundExtMode, useLogical = useLogicalBack)
            onExtensionUpdate(activeExtLabel, report)

            if (boundExtMode == null) {
                bound.cameraControl.enableTorch(state.flashMode == FlashMode.TORCH)
            } else {
                bound.cameraControl.enableTorch(false)
            }

            if (state.captureFormat != CaptureFormat.PRO) {
                applyExposureCompensation(state.evCompensation)
            }

            try {
                val chars = Camera2CameraInfo.extractCameraCharacteristics(bound.cameraInfo)
                minFocusDistanceDiopters = chars.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE) ?: 0f
            } catch (_: Throwable) {
            }

            // FIX v30 ZOOM: divide per 3.5x SOLO se siamo davvero agganciati all'ID fisico del teleobiettivo.
            // Su camera logica (o fallback DEFAULT_BACK_CAMERA) applica sempre displayZoom diretto (3.5x, 7x, ecc.).
            val desiredZoomNow = when {
                isUsingPhysicalTeleCamera -> (state.displayZoom / 3.5f).coerceIn(1.0f, 120.0f / 3.5f)
                !useLogicalBack && state.activeLens == LensType.ULTRAWIDE && boundExtMode == null && discoveredLenses.any { it.lensType == LensType.ULTRAWIDE } -> 1.0f
                state.activeLens == LensType.FRONT -> state.displayZoom.coerceIn(1.0f, 2.0f)
                else -> state.displayZoom.coerceAtLeast(0.6f)
            }
            pendingZoomAfterBind = desiredZoomNow

            // FIX v27 ZOOM: osserva zoomState e riapplica lo zoom finché la sessione Oppo non conferma il valore
            val boundRef = bound
            fun applyClampedZoom(target: Float) {
                if (boundRef !== camera) return
                val zsNow = boundRef.cameraInfo.zoomState.value ?: return
                currentMaxHwZoomRatio = zsNow.maxZoomRatio
                val clamped = target.coerceIn(zsNow.minZoomRatio, zsNow.maxZoomRatio)
                boundRef.cameraControl.setZoomRatio(clamped)
            }

            applyClampedZoom(desiredZoomNow)
            boundRef.cameraInfo.zoomState.observe(lifecycleOwner) { zs ->
                if (zs == null || boundRef !== camera) return@observe
                currentMaxHwZoomRatio = zs.maxZoomRatio
                onZoomBounds(zs.minZoomRatio, zs.maxZoomRatio)
                val activeWanted = pendingZoomAfterBind ?: lastBoundState?.let { st ->
                    if (currentBindSignature?.useLogical == true) st.displayZoom.coerceAtLeast(0.6f) else st.lensZoomRatio
                }
                if (activeWanted != null && activeWanted > 1.05f) {
                    val clamped = activeWanted.coerceIn(zs.minZoomRatio, zs.maxZoomRatio)
                    if (abs(zs.zoomRatio - clamped) > 0.08f) {
                        pendingZoomAfterBind = activeWanted
                        boundRef.cameraControl.setZoomRatio(clamped)
                    } else if (zs.maxZoomRatio > 1.05f) {
                        pendingZoomAfterBind = null
                    }
                }
            }

            isBinding.set(false)

            // FIX v29 ZOOM: cancella eventuali retry vecchi prima di programmare i nuovi
            cancelZoomRetries()
            val settleDelays = longArrayOf(120L, 320L, 650L, 1100L)
            for (dMs in settleDelays) {
                val r = Runnable {
                    if (boundRef !== camera || isBinding.get()) return@Runnable
                    val target = pendingZoomAfterBind ?: return@Runnable
                    val cur = boundRef.cameraInfo.zoomState.value ?: return@Runnable
                    val clamped = target.coerceIn(cur.minZoomRatio, cur.maxZoomRatio)
                    if (abs(cur.zoomRatio - clamped) > 0.08f) {
                        boundRef.cameraControl.setZoomRatio(clamped)
                    } else if (cur.maxZoomRatio > 1.05f || target <= 1.05f) {
                        pendingZoomAfterBind = null
                    }
                }
                zoomRetryRunnables.add(r)
                mainHandler.postDelayed(r, dMs)
            }
        } catch (e: Exception) {
            isBinding.set(false)
            currentBindSignature = null
            Log.e("Reno14FreshCam", "Errore avvio fotocamera", e)
            onBanner("Attivazione ${state.activeLens.label}")
        }
    }

    private fun applyFlashBuilder(builder: ImageCapture.Builder, flashMode: FlashMode) {
        when (flashMode) {
            FlashMode.OFF -> builder.setFlashMode(ImageCapture.FLASH_MODE_OFF)
            FlashMode.AUTO -> builder.setFlashMode(ImageCapture.FLASH_MODE_AUTO)
            FlashMode.ON -> builder.setFlashMode(ImageCapture.FLASH_MODE_ON)
            FlashMode.TORCH -> builder.setFlashMode(ImageCapture.FLASH_MODE_OFF)
        }
    }

    fun applyExposureCompensation(ev: Int) {
        val cam = camera ?: return
        val range = cam.cameraInfo.exposureState.exposureCompensationRange
        if (range.lower < range.upper) {
            cam.cameraControl.setExposureCompensationIndex(ev.coerceIn(range.lower, range.upper))
        }
    }

    fun applyFlashLive(flashMode: FlashMode) {
        // Non forzare mai Flash/Torcia dentro ExtensionMode.NIGHT (causa stallo HAL su Oppo)
        if (activeExtensionModeId == ExtensionMode.NIGHT) {
            imageCapture?.flashMode = ImageCapture.FLASH_MODE_OFF
            camera?.cameraControl?.enableTorch(false)
            return
        }
        val cap = imageCapture
        when (flashMode) {
            FlashMode.OFF -> {
                cap?.flashMode = ImageCapture.FLASH_MODE_OFF
                camera?.cameraControl?.enableTorch(false)
            }
            FlashMode.AUTO -> {
                cap?.flashMode = ImageCapture.FLASH_MODE_AUTO
                camera?.cameraControl?.enableTorch(false)
            }
            FlashMode.ON -> {
                cap?.flashMode = ImageCapture.FLASH_MODE_ON
                camera?.cameraControl?.enableTorch(false)
            }
            FlashMode.TORCH -> {
                cap?.flashMode = ImageCapture.FLASH_MODE_OFF
                camera?.cameraControl?.enableTorch(true)
            }
        }
    }

    fun setDisplayZoom(displayZoom: Float, activeLens: LensType) {
        // Aggiorna anche lastBoundState così un eventuale rebind non torna mai a uno zoom vecchio
        val prevState = lastBoundState
        lastBoundState = prevState?.copy(displayZoom = displayZoom, activeLens = activeLens)

        // FIX v29 ZOOM: se stiamo per cambiare lente fisica o entrare in Tele HW+ logico,
        // NON inviare uno zoom 1.0f sbagliato sulla vecchia sessione prima del rebind!
        val currentSig = currentBindSignature
        val isLogicalSession = (currentSig?.useLogical == true)
        if (!isLogicalSession && currentSig?.physicalLens != null && currentSig.physicalLens != activeLens) {
            cancelZoomRetries()
            return
        }

        val targetHwRatio = when {
            isUsingPhysicalTeleCamera -> (displayZoom / 3.5f).coerceIn(1.0f, 120.0f / 3.5f)
            activeLens == LensType.ULTRAWIDE && !isLogicalSession && discoveredLenses.any { it.lensType == LensType.ULTRAWIDE } -> 1.0f
            activeLens == LensType.FRONT -> displayZoom.coerceIn(1.0f, 2.0f)
            else -> displayZoom.coerceAtLeast(0.6f)
        }
        setZoom(targetHwRatio)
    }

    fun setZoom(ratio: Float) {
        cancelZoomRetries()
        pendingZoomAfterBind = ratio
        if (isBinding.get()) return
        val cam = camera ?: return
        val zs = cam.cameraInfo.zoomState.value ?: return
        currentMaxHwZoomRatio = zs.maxZoomRatio
        val clamped = ratio.coerceIn(zs.minZoomRatio, zs.maxZoomRatio)
        cam.cameraControl.setZoomRatio(clamped)
        for (dMs in longArrayOf(180L, 450L)) {
            val r = Runnable {
                if (camera === cam && !isBinding.get()) {
                    val cur = cam.cameraInfo.zoomState.value
                    val wanted = pendingZoomAfterBind
                    if (cur != null && wanted != null) {
                        val c = wanted.coerceIn(cur.minZoomRatio, cur.maxZoomRatio)
                        if (abs(cur.zoomRatio - c) > 0.08f) {
                            cam.cameraControl.setZoomRatio(c)
                        }
                    }
                }
            }
            zoomRetryRunnables.add(r)
            mainHandler.postDelayed(r, dMs)
        }
    }

    fun applyFocusPoint(x: Float, y: Float, w: Float, h: Float, keepLocked: Boolean) {
        val cam = camera ?: return
        val pt = SurfaceOrientedMeteringPointFactory(w, h).createPoint(x, y)
        val builder = FocusMeteringAction.Builder(pt, FocusMeteringAction.FLAG_AF or FocusMeteringAction.FLAG_AE)
        if (keepLocked) builder.disableAutoCancel() else builder.setAutoCancelDuration(3, TimeUnit.SECONDS)
        cam.cameraControl.startFocusAndMetering(builder.build())
    }

    fun clearFocusLock() {
        camera?.cameraControl?.cancelFocusAndMetering()
    }

    @SuppressLint("MissingPermission")
    private fun getLastKnownLocation(): Location? {
        val fine = ContextCompat.checkSelfPermission(context, Manifest.permission.ACCESS_FINE_LOCATION) == PackageManager.PERMISSION_GRANTED
        val coarse = ContextCompat.checkSelfPermission(context, Manifest.permission.ACCESS_COARSE_LOCATION) == PackageManager.PERMISSION_GRANTED
        if (!fine && !coarse) return null

        val lm = context.getSystemService(Context.LOCATION_SERVICE) as? LocationManager ?: return null
        val providers = lm.getProviders(true)
        var best: Location? = null
        for (p in providers) {
            val loc = try { lm.getLastKnownLocation(p) } catch (_: Exception) { null }
            if (loc != null && (best == null || loc.accuracy < best.accuracy)) {
                best = loc
            }
        }
        return best
    }

    private fun extractExifMapFromBytes(jpegBytes: ByteArray): Map<String, String> {
        val map = mutableMapOf<String, String>()
        try {
            val exif = ExifInterface(ByteArrayInputStream(jpegBytes))
            for (tag in exifTagsToCopy) {
                val value = exif.getAttribute(tag)
                if (!value.isNullOrBlank()) map[tag] = value
            }
        } catch (e: Exception) {
            Log.w("Reno14FreshCam", "Lettura EXIF bytes parziale", e)
        }
        return map
    }

    private fun extractExifMapFromFile(file: File): Map<String, String> {
        val map = mutableMapOf<String, String>()
        try {
            val exif = ExifInterface(file.absolutePath)
            for (tag in exifTagsToCopy) {
                val value = exif.getAttribute(tag)
                if (!value.isNullOrBlank()) map[tag] = value
            }
        } catch (e: Exception) {
            Log.w("Reno14FreshCam", "Lettura EXIF file parziale", e)
        }
        return map
    }

    private fun readExifRotationDegrees(file: File): Int {
        return try {
            val exif = ExifInterface(file.absolutePath)
            when (exif.getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)) {
                ExifInterface.ORIENTATION_ROTATE_90 -> 90
                ExifInterface.ORIENTATION_ROTATE_180 -> 180
                ExifInterface.ORIENTATION_ROTATE_270 -> 270
                else -> 0
            }
        } catch (_: Throwable) {
            0
        }
    }

    fun shootInstant(
        snapshot: FreshCamState,
        onStatus: (String) -> Unit,
        onCaptureUnlocked: () -> Unit,
        onBackgroundQueueChanged: (Int) -> Unit,
        onResult: (uriString: String?, message: String) -> Unit
    ) {
        if (isBinding.get()) {
            onCaptureUnlocked()
            onResult(null, "Attendi un istante: cambio ottica in corso...")
            return
        }

        val canUseRawInRam = snapshot.rawInRamEnabled &&
            snapshot.shootingMode == ShootingMode.PHOTO &&
            snapshot.captureFormat == CaptureFormat.NORMAL &&
            activeExtensionModeId == null &&
            (snapshot.activeLens == LensType.MAIN_50MP || snapshot.activeLens == LensType.TELE_50MP)

        if (canUseRawInRam && pendingBgJobs.get() < 2) {
            val camId = cameraIdForLens(snapshot.activeLens)
            if (camId != null) {
                shootRawInRamToBackground(
                    cameraId = camId,
                    snapshot = snapshot,
                    onStatus = onStatus,
                    onCaptureUnlocked = onCaptureUnlocked,
                    onBackgroundQueueChanged = onBackgroundQueueChanged,
                    onResult = onResult
                )
                return
            }
        }

        // FIX v24: Per TUTTI gli scatti con Estensione HW Oppo (HW Tele+ / HW Bokeh) usa il percorso
        // OutputFileOptions (CTS-verified) con Watchdog anti-blocco da 9.5s e cooldown HAL 350ms!
        if (activeExtensionModeId != null) {
            shootHwExtensionSafePath(
                snapshot = snapshot,
                onStatus = onStatus,
                onCaptureUnlocked = onCaptureUnlocked,
                onBackgroundQueueChanged = onBackgroundQueueChanged,
                onResult = onResult
            )
            return
        }

        shootStandardPath(
            snapshot = snapshot,
            onStatus = onStatus,
            onCaptureUnlocked = onCaptureUnlocked,
            onBackgroundQueueChanged = onBackgroundQueueChanged,
            onResult = onResult
        )
    }

    /**
     * Percorso dedicato e anti-blocco per Estensioni HW Oppo (HW Tele+ / HW Bokeh):
     * - Usa ImageCapture.OutputFileOptions (salvataggio diretto su MediaStore o file temporaneo)
     *   invece di OnImageCapturedCallback/ImageProxy che mandava in deadlock l'HAL ColorOS.
     * - Watchdog automatico da 9.5s: se l'HAL Oppo si blocca, sblocca lo scatto e ripristina la sessione!
     * - Cooldown di 350ms a fine scatto per permettere scatti ravvicinati di confronto senza blocchi.
     */
    private fun shootHwExtensionSafePath(
        snapshot: FreshCamState,
        onStatus: (String) -> Unit,
        onCaptureUnlocked: () -> Unit,
        onBackgroundQueueChanged: (Int) -> Unit,
        onResult: (uriString: String?, message: String) -> Unit
    ) {
        val cap = imageCapture ?: run {
            onCaptureUnlocked()
            onResult(null, "Fotocamera non pronta")
            return
        }

        val capturedLocation = if (snapshot.locationTagEnabled) getLastKnownLocation() else null
        val extLabel = snapshot.activeHardwareExtension ?: "HW Tele+"

        val requestedRatio = if (currentBindSignature?.useLogical == true || snapshot.forceLogicalHwExtensions) snapshot.displayZoom else snapshot.lensZoomRatio
        val digitalExtraZoom = if (requestedRatio > currentMaxHwZoomRatio && snapshot.displayZoom >= 3.45f) {
            (requestedRatio / currentMaxHwZoomRatio).coerceIn(1.0f, 6.0f)
        } else {
            1.0f
        }

        val needsPostProcess = snapshot.aiPreset.isEnabled ||
            snapshot.profile != CameraProfile.NATURAL ||
            abs(snapshot.brightnessBoost) >= 0.005f ||
            snapshot.postSavePolishEnabled ||
            digitalExtraZoom > 1.03f

        onStatus("Scatto $extLabel (tieni fermo)...")

        val completed = AtomicBoolean(false)
        val watchdogFired = AtomicBoolean(false)
        val watchdog = Runnable {
            if (completed.compareAndSet(false, true)) {
                watchdogFired.set(true)
                Log.w("Reno14FreshCam", "Watchdog 18s: timeout HAL su $extLabel, sblocco scatto...")
                onCaptureUnlocked()
                onResult(null, "HAL $extLabel lento: attesa sbloccata (riprova o usa AI Locale)")
                // Riaggancia solo se non ci sono job pesanti in corso
                mainHandler.postDelayed({
                    if (!isBinding.get()) rebindLastPreview(forceRebind = true)
                }, 400L)
            }
        }
        // FIX v27: 18 secondi per dare tempo ad Oppo ExtensionMode.NIGHT anche quando AI/TFLite lavora in background
        mainHandler.postDelayed(watchdog, 18000L)

        fun finishUnlockWithCooldown() {
            val cooldownMs = if (snapshot.aiPreset.isTfliteSr) 750L else 500L
            mainHandler.postDelayed({
                onCaptureUnlocked()
            }, cooldownMs)
        }

        // FIX v29 TELE HW+: usa SEMPRE il percorso MediaStore OutputFileOptions (l'unico 100% compatibile
        // con Oppo ExtensionMode.NIGHT). Se AI Locale o TFLite è attivo, rilegge l'URI salvato e lo rifinisce!
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss_SSS", Locale.ITALY).format(Date())
        val zoomTag = "${String.format(Locale.US, "%.1f", snapshot.displayZoom)}x"
        val name = "FreshCam_HWTele_${zoomTag}_$stamp.jpg"
        val values = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, name)
            put(MediaStore.MediaColumns.MIME_TYPE, "image/jpeg")
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/Reno14FreshCam")
            }
        }
        val outOpts = ImageCapture.OutputFileOptions.Builder(
            context.contentResolver,
            MediaStore.Images.Media.EXTERNAL_CONTENT_URI,
            values
        ).build()

        try {
            cap.takePicture(
                outOpts,
                directSaveExecutor,
                object : ImageCapture.OnImageSavedCallback {
                    override fun onImageSaved(outputFileResults: ImageCapture.OutputFileResults) {
                        val wasFirst = completed.compareAndSet(false, true)
                        mainHandler.removeCallbacks(watchdog)

                        val savedUri = outputFileResults.savedUri
                        if (savedUri == null) {
                            if (wasFirst) {
                                ContextCompat.getMainExecutor(context).execute {
                                    onCaptureUnlocked()
                                    onResult(null, "Errore salvataggio $extLabel")
                                }
                            }
                            return
                        }

                        if (!needsPostProcess) {
                            if (capturedLocation != null) {
                                tagGpsOnUri(savedUri, capturedLocation)
                            }
                            val gpsNote = if (capturedLocation != null) " · GPS" else ""
                            val zoomNote = String.format(Locale.US, "%.1fx", snapshot.displayZoom)
                            if (wasFirst) {
                                ContextCompat.getMainExecutor(context).execute {
                                    finishUnlockWithCooldown()
                                    onResult(savedUri.toString(), "Salvata: $extLabel $zoomNote$gpsNote")
                                }
                            }
                            return
                        }

                        // needsPostProcess == true (AI Locale GPU o TFLite SR)
                        if (wasFirst) {
                            ContextCompat.getMainExecutor(context).execute {
                                if (snapshot.backgroundProcessingEnabled) {
                                    finishUnlockWithCooldown()
                                } else {
                                    onStatus("Rifinitura AI su $extLabel...")
                                }
                            }
                        }

                        mainHandler.postDelayed({
                            enqueueFastUriProcessing(
                                targetUri = savedUri,
                                snapshot = snapshot,
                                digitalExtraZoom = digitalExtraZoom,
                                capturedLocation = capturedLocation,
                                onCaptureUnlocked = onCaptureUnlocked,
                                onBackgroundQueueChanged = onBackgroundQueueChanged,
                                onResult = onResult
                            )
                        }, 250L)
                    }

                    override fun onError(exception: ImageCaptureException) {
                        if (!completed.compareAndSet(false, true)) return
                        mainHandler.removeCallbacks(watchdog)
                        Log.e("Reno14FreshCam", "Errore $extLabel", exception)
                        ContextCompat.getMainExecutor(context).execute {
                            onCaptureUnlocked()
                            onResult(null, "Errore $extLabel: ${exception.message}")
                        }
                    }
                }
            )
        } catch (t: Throwable) {
            if (completed.compareAndSet(false, true)) {
                mainHandler.removeCallbacks(watchdog)
                onCaptureUnlocked()
                onResult(null, "Errore avvio $extLabel: ${t.localizedMessage}")
            }
        }
    }

    private fun enqueueFastUriProcessing(
        targetUri: Uri,
        snapshot: FreshCamState,
        digitalExtraZoom: Float,
        capturedLocation: Location?,
        onCaptureUnlocked: () -> Unit,
        onBackgroundQueueChanged: (Int) -> Unit,
        onResult: (uriString: String?, message: String) -> Unit
    ) {
        val queueSize = pendingBgJobs.incrementAndGet()
        ContextCompat.getMainExecutor(context).execute {
            onBackgroundQueueChanged(queueSize)
        }

        backgroundProcessor.execute {
            var decodedBmp: Bitmap? = null
            var resultBmp: Bitmap? = null
            try {
                val rawBytes = context.contentResolver.openInputStream(targetUri)?.use { it.readBytes() }
                if (rawBytes == null || rawBytes.size < 1024) {
                    ContextCompat.getMainExecutor(context).execute {
                        onResult(targetUri.toString(), "Salvata: ${snapshot.activeHardwareExtension ?: "HW Tele+"} (base)")
                    }
                    return@execute
                }

                val exifMap = extractExifMapFromBytes(rawBytes)
                val rotationDegrees = try {
                    val exif = ExifInterface(ByteArrayInputStream(rawBytes))
                    when (exif.getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)) {
                        ExifInterface.ORIENTATION_ROTATE_90 -> 90
                        ExifInterface.ORIENTATION_ROTATE_180 -> 180
                        ExifInterface.ORIENTATION_ROTATE_270 -> 270
                        else -> 0
                    }
                } catch (_: Throwable) { 0 }

                decodedBmp = decodeBoundedBitmap(rawBytes, maxSide = 4400)
                if (decodedBmp == null) {
                    ContextCompat.getMainExecutor(context).execute {
                        onResult(targetUri.toString(), "Salvata: ${snapshot.activeHardwareExtension ?: "HW Tele+"} (base)")
                    }
                    return@execute
                }

                val outcome = neuralEngine.processSingleFrame(
                    sourceFrame = decodedBmp,
                    rotationDegrees = rotationDegrees,
                    profile = snapshot.profile,
                    profileIntensity = snapshot.profileIntensity,
                    brightnessBoost = snapshot.brightnessBoost,
                    aiPreset = snapshot.aiPreset,
                    activeHardwareExtension = snapshot.activeHardwareExtension,
                    activeLens = snapshot.activeLens,
                    displayZoom = snapshot.displayZoom,
                    digitalExtraZoom = digitalExtraZoom,
                    cloudEndpointUrl = snapshot.cloudEndpointUrl,
                    cloudApiKey = snapshot.cloudApiKey,
                    postSavePolish = snapshot.postSavePolishEnabled
                )

                resultBmp = outcome.bitmap
                if (resultBmp !== decodedBmp && !decodedBmp.isRecycled) {
                    decodedBmp.recycle()
                    decodedBmp = null
                }

                // Sovrascrive in-place lo stesso URI già salvato in Galleria
                context.contentResolver.openOutputStream(targetUri, "wt")?.use { out ->
                    resultBmp.compress(Bitmap.CompressFormat.JPEG, snapshot.jpegQuality.coerceIn(85, 100), out)
                    out.flush()
                }

                // Ripristina EXIF e GPS sull'URI aggiornato
                try {
                    context.contentResolver.openFileDescriptor(targetUri, "rw")?.use { pfd ->
                        val exif = ExifInterface(pfd.fileDescriptor)
                        for ((k, v) in exifMap) {
                            exif.setAttribute(k, v)
                        }
                        exif.setAttribute(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL.toString())
                        if (capturedLocation != null) {
                            exif.setGpsInfo(capturedLocation)
                        }
                        exif.saveAttributes()
                    }
                } catch (_: Throwable) {
                }

                val gpsNote = if (capturedLocation != null) " · GPS" else ""
                ContextCompat.getMainExecutor(context).execute {
                    onResult(targetUri.toString(), "Salvata: ${outcome.modeApplied}$gpsNote")
                }
            } catch (t: Throwable) {
                Log.e("Reno14FreshCam", "Errore rifinitura URI HW", t)
                ContextCompat.getMainExecutor(context).execute {
                    onResult(targetUri.toString(), "Salvata base HW (AI fallback: ${t.javaClass.simpleName})")
                }
            } finally {
                try {
                    if (decodedBmp != null && !decodedBmp.isRecycled) decodedBmp.recycle()
                    if (resultBmp != null && !resultBmp.isRecycled) resultBmp.recycle()
                } catch (_: Throwable) {}
                val left = pendingBgJobs.decrementAndGet().coerceAtLeast(0)
                ContextCompat.getMainExecutor(context).execute {
                    onBackgroundQueueChanged(left)
                    if (!snapshot.backgroundProcessingEnabled) onCaptureUnlocked()
                }
            }
        }
    }

    private fun tagGpsOnUri(uri: Uri, location: Location) {
        try {
            context.contentResolver.openFileDescriptor(uri, "rw")?.use { pfd ->
                val exif = ExifInterface(pfd.fileDescriptor)
                exif.setGpsInfo(location)
                exif.saveAttributes()
            }
        } catch (e: Exception) {
            Log.w("Reno14FreshCam", "GPS tag parziale", e)
        }
    }

    private fun shootRawInRamToBackground(
        cameraId: String,
        snapshot: FreshCamState,
        onStatus: (String) -> Unit,
        onCaptureUnlocked: () -> Unit,
        onBackgroundQueueChanged: (Int) -> Unit,
        onResult: (uriString: String?, message: String) -> Unit
    ) {
        val capturedLocation = if (snapshot.locationTagEnabled) getLastKnownLocation() else null
        val frameCount = 4

        onStatus("Cattura raffica RAW ${frameCount}x in RAM...")

        ContextCompat.getMainExecutor(context).execute {
            try {
                cameraProvider?.unbindAll()
                currentBindSignature = null
            } catch (_: Throwable) {
            }

            rawCaptureExecutor.execute {
                val res = rawCapturer.captureRawBurstBlocking(
                    cameraId = cameraId,
                    frameCount = frameCount,
                    evCompensation = snapshot.evCompensation,
                    stabilizationEnabled = snapshot.stabilizationEnabled
                )

                if (res.isFailure) {
                    val reason = res.exceptionOrNull()?.message ?: "RAW non disponibile"
                    Log.w("Reno14FreshCam", "Fallback da RAW-in-RAM: $reason")
                    rebindLastPreview(forceRebind = true) {
                        shootStandardPath(
                            snapshot = snapshot.copy(rawInRamEnabled = false),
                            onStatus = onStatus,
                            onCaptureUnlocked = onCaptureUnlocked,
                            onBackgroundQueueChanged = onBackgroundQueueChanged,
                            onResult = { uri, msg ->
                                onResult(uri, "$msg (fallback RAW)")
                            }
                        )
                    }
                    return@execute
                }

                val payload = res.getOrThrow()

                rebindLastPreview(forceRebind = true) {
                    if (snapshot.backgroundProcessingEnabled) {
                        onCaptureUnlocked()
                    }
                }

                val queueSize = pendingBgJobs.incrementAndGet()
                ContextCompat.getMainExecutor(context).execute {
                    onBackgroundQueueChanged(queueSize)
                    if (!snapshot.backgroundProcessingEnabled) {
                        onStatus("Fusione RAW → JPEG...")
                    }
                }

                backgroundProcessor.execute {
                    try {
                        val digitalZoom = if (snapshot.activeLens == LensType.TELE_50MP) {
                            (snapshot.displayZoom / 3.5f).coerceIn(1.0f, 34.0f)
                        } else {
                            snapshot.displayZoom.coerceIn(1.0f, 3.45f)
                        }

                        val rawOutcome = rawEngine.processRawBurst(
                            payload = payload,
                            profile = snapshot.profile,
                            profileIntensity = snapshot.profileIntensity,
                            brightnessBoost = snapshot.brightnessBoost,
                            digitalZoomRatio = digitalZoom,
                            keepCroppedForNeuralZoom = false,
                            activeLens = snapshot.activeLens,
                            postSavePolish = snapshot.postSavePolishEnabled
                        )

                        var finalBitmap = rawOutcome.bitmap
                        var finalLabel = rawOutcome.modeApplied

                        if (snapshot.aiPreset.isEnabled && snapshot.aiPreset.isCloud) {
                            val (cloudBmp, cloudMsg) = neuralEngine.applyFreeCloudToBitmap(
                                source = finalBitmap,
                                level = snapshot.aiPreset.level,
                                cloudEndpointUrl = snapshot.cloudEndpointUrl,
                                cloudApiKey = snapshot.cloudApiKey
                            )
                            finalBitmap = cloudBmp
                            finalLabel = "$finalLabel · $cloudMsg"
                        }

                        val uri = saveBitmapAsLightweightJpeg(
                            bitmap = finalBitmap,
                            snapshot = snapshot,
                            rawMeta = payload.meta,
                            exifMap = emptyMap(),
                            capturedLocation = capturedLocation
                        )
                        if (!finalBitmap.isRecycled) finalBitmap.recycle()

                        val gpsNote = if (capturedLocation != null) " · GPS" else ""
                        val msg = if (uri != null) "Salvata: $finalLabel$gpsNote" else "Errore salvataggio in Galleria"

                        val left = pendingBgJobs.decrementAndGet().coerceAtLeast(0)
                        ContextCompat.getMainExecutor(context).execute {
                            onBackgroundQueueChanged(left)
                            if (!snapshot.backgroundProcessingEnabled) onCaptureUnlocked()
                            onResult(uri, msg)
                        }
                    } catch (t: Throwable) {
                        Log.e("Reno14FreshCam", "Errore elaborazione RAW in background", t)
                        val left = pendingBgJobs.decrementAndGet().coerceAtLeast(0)
                        ContextCompat.getMainExecutor(context).execute {
                            onBackgroundQueueChanged(left)
                            if (!snapshot.backgroundProcessingEnabled) onCaptureUnlocked()
                            onResult(null, "Errore fusione RAW: ${t.localizedMessage}")
                        }
                    }
                }
            }
        }
    }

    private fun shootStandardPath(
        snapshot: FreshCamState,
        onStatus: (String) -> Unit,
        onCaptureUnlocked: () -> Unit,
        onBackgroundQueueChanged: (Int) -> Unit,
        onResult: (uriString: String?, message: String) -> Unit
    ) {
        val cap = imageCapture ?: run {
            onCaptureUnlocked()
            onResult(null, "Fotocamera non pronta")
            return
        }

        val capturedLocation = if (snapshot.locationTagEnabled) getLastKnownLocation() else null

        val requestedRatio = if (currentBindSignature?.useLogical == true) snapshot.displayZoom else snapshot.lensZoomRatio
        val digitalExtraZoom = if (requestedRatio > currentMaxHwZoomRatio && snapshot.displayZoom >= 3.45f) {
            (requestedRatio / currentMaxHwZoomRatio).coerceIn(1.0f, 6.0f)
        } else {
            1.0f
        }

        val isDirectPassthrough = !snapshot.aiPreset.isEnabled &&
            snapshot.profile == CameraProfile.NATURAL &&
            abs(snapshot.brightnessBoost) < 0.005f &&
            !snapshot.postSavePolishEnabled &&
            digitalExtraZoom <= 1.03f

        val completed = AtomicBoolean(false)
        lateinit var watchdog: Runnable
        watchdog = Runnable {
            if (completed.compareAndSet(false, true)) {
                Log.w("Reno14FreshCam", "Watchdog 6s: scatto bloccato, sblocco e ripristino sessione")
                onCaptureUnlocked()
                onResult(null, "Scatto bloccato: sbloccato e ripristinato")
                if (!isBinding.get()) {
                    rebindLastPreview(forceRebind = true)
                }
            }
        }
        mainHandler.postDelayed(watchdog, 6000L)

        try {
            cap.takePicture(
                ContextCompat.getMainExecutor(context),
                object : ImageCapture.OnImageCapturedCallback() {
                    override fun onCaptureSuccess(imageProxy: ImageProxy) {
                        if (!completed.compareAndSet(false, true)) {
                            try { imageProxy.close() } catch (_: Throwable) {}
                            return
                        }
                        mainHandler.removeCallbacks(watchdog)

                        var rawJpegBytes: ByteArray? = null
                        var fallbackBmp: Bitmap? = null
                        val deg = imageProxy.imageInfo.rotationDegrees

                        try {
                            if (imageProxy.format == ImageFormat.JPEG) {
                                val buf = imageProxy.planes[0].buffer
                                val arr = ByteArray(buf.remaining())
                                buf.get(arr)
                                rawJpegBytes = arr
                            } else {
                                fallbackBmp = proxyToBitmap(imageProxy)
                            }
                        } catch (t: Throwable) {
                            Log.e("Reno14FreshCam", "Errore lettura frame", t)
                        } finally {
                            try { imageProxy.close() } catch (_: Throwable) {}
                        }

                        if (isDirectPassthrough && rawJpegBytes != null) {
                            onCaptureUnlocked()
                            saveDirectJpegBytes(
                                jpegBytes = rawJpegBytes,
                                rotationDegrees = deg,
                                snapshot = snapshot,
                                capturedLocation = capturedLocation,
                                onResult = onResult
                            )
                            return
                        }

                        if (rawJpegBytes == null && fallbackBmp == null) {
                            onCaptureUnlocked()
                            onResult(null, "Errore acquisizione immagine: ripristino...")
                            if (!isBinding.get()) rebindLastPreview(forceRebind = true)
                            return
                        }

                        if (snapshot.backgroundProcessingEnabled) {
                            onCaptureUnlocked()
                        } else {
                            onStatus("Elaborazione AI Locale GPU...")
                        }

                        val useBurstFusion = snapshot.captureFormat == CaptureFormat.NORMAL &&
                            (snapshot.aiPreset.isEnabled || snapshot.displayZoom >= 3.45f)

                        if (useBurstFusion && rawJpegBytes != null) {
                            enqueueMultiFrameBurstProcessing(
                                cap = cap,
                                firstJpegBytes = rawJpegBytes,
                                firstRotationDegrees = deg,
                                snapshot = snapshot,
                                digitalExtraZoom = digitalExtraZoom,
                                capturedLocation = capturedLocation,
                                onCaptureUnlocked = onCaptureUnlocked,
                                onBackgroundQueueChanged = onBackgroundQueueChanged,
                                onResult = onResult
                            )
                        } else {
                            enqueueFastSingleFrameProcessing(
                                jpegBytes = rawJpegBytes,
                                fallbackBmp = fallbackBmp,
                                rotationDegrees = deg,
                                snapshot = snapshot,
                                digitalExtraZoom = digitalExtraZoom,
                                capturedLocation = capturedLocation,
                                onCaptureUnlocked = onCaptureUnlocked,
                                onBackgroundQueueChanged = onBackgroundQueueChanged,
                                onResult = onResult
                            )
                        }
                    }

                    override fun onError(exception: ImageCaptureException) {
                        if (!completed.compareAndSet(false, true)) return
                        mainHandler.removeCallbacks(watchdog)
                        Log.e("Reno14FreshCam", "onError scatto", exception)
                        onCaptureUnlocked()
                        onResult(null, "Errore scatto: ripristino fotocamera...")
                        if (!isBinding.get()) rebindLastPreview(forceRebind = true)
                    }
                }
            )
        } catch (t: Throwable) {
            if (completed.compareAndSet(false, true)) {
                mainHandler.removeCallbacks(watchdog)
                Log.e("Reno14FreshCam", "Eccezione avvio scatto", t)
                onCaptureUnlocked()
                onResult(null, "Errore avvio scatto: ripristino...")
                if (!isBinding.get()) rebindLastPreview(forceRebind = true)
            }
        }
    }

    private fun decodeBoundedBitmap(jpegBytes: ByteArray, maxSide: Int): Bitmap? {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(jpegBytes, 0, jpegBytes.size, bounds)
        var sample = 1
        val longest = max(bounds.outWidth, bounds.outHeight)
        while (longest / (sample * 2) >= maxSide) {
            sample *= 2
        }
        val opts = BitmapFactory.Options().apply {
            inSampleSize = sample
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        return BitmapFactory.decodeByteArray(jpegBytes, 0, jpegBytes.size, opts)
    }

    private fun decodeBoundedFile(file: File, maxSide: Int): Bitmap? {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(file.absolutePath, bounds)
        var sample = 1
        val longest = max(bounds.outWidth, bounds.outHeight)
        while (longest / (sample * 2) >= maxSide) {
            sample *= 2
        }
        val opts = BitmapFactory.Options().apply {
            inSampleSize = sample
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        return BitmapFactory.decodeFile(file.absolutePath, opts)
    }

    private fun enqueueFastFileProcessing(
        tempFile: File,
        snapshot: FreshCamState,
        digitalExtraZoom: Float,
        capturedLocation: Location?,
        onCaptureUnlocked: () -> Unit,
        onBackgroundQueueChanged: (Int) -> Unit,
        onResult: (uriString: String?, message: String) -> Unit
    ) {
        val queueSize = pendingBgJobs.incrementAndGet()
        ContextCompat.getMainExecutor(context).execute {
            onBackgroundQueueChanged(queueSize)
        }

        backgroundProcessor.execute {
            var decodedBmp: Bitmap? = null
            var resultBmp: Bitmap? = null
            try {
                val exifMap = extractExifMapFromFile(tempFile)
                val rotationDegrees = readExifRotationDegrees(tempFile)
                decodedBmp = decodeBoundedFile(tempFile, maxSide = 4400)
                if (decodedBmp == null) {
                    ContextCompat.getMainExecutor(context).execute {
                        onResult(null, "Errore decodifica scatto HW")
                    }
                    return@execute
                }

                val outcome = neuralEngine.processSingleFrame(
                    sourceFrame = decodedBmp,
                    rotationDegrees = rotationDegrees,
                    profile = snapshot.profile,
                    profileIntensity = snapshot.profileIntensity,
                    brightnessBoost = snapshot.brightnessBoost,
                    aiPreset = snapshot.aiPreset,
                    activeHardwareExtension = snapshot.activeHardwareExtension,
                    activeLens = snapshot.activeLens,
                    displayZoom = snapshot.displayZoom,
                    digitalExtraZoom = digitalExtraZoom,
                    cloudEndpointUrl = snapshot.cloudEndpointUrl,
                    cloudApiKey = snapshot.cloudApiKey,
                    postSavePolish = snapshot.postSavePolishEnabled
                )

                resultBmp = outcome.bitmap
                if (resultBmp !== decodedBmp && !decodedBmp.isRecycled) {
                    decodedBmp.recycle()
                    decodedBmp = null
                }

                val uri = saveBitmapAsLightweightJpeg(
                    bitmap = resultBmp,
                    snapshot = snapshot,
                    rawMeta = null,
                    exifMap = exifMap,
                    capturedLocation = capturedLocation
                )

                val gpsNote = if (capturedLocation != null) " · GPS" else ""
                val msg = if (uri != null) "Salvata: ${outcome.modeApplied}$gpsNote" else "Errore salvataggio in Galleria"

                ContextCompat.getMainExecutor(context).execute {
                    onResult(uri, msg)
                }
            } catch (t: Throwable) {
                Log.e("Reno14FreshCam", "Errore elaborazione file HW", t)
                ContextCompat.getMainExecutor(context).execute {
                    onResult(null, "Errore foto: ${t.localizedMessage}")
                }
            } finally {
                try { tempFile.delete() } catch (_: Throwable) {}
                try {
                    if (decodedBmp != null && !decodedBmp.isRecycled) decodedBmp.recycle()
                    if (resultBmp != null && !resultBmp.isRecycled) resultBmp.recycle()
                } catch (_: Throwable) {}
                val left = pendingBgJobs.decrementAndGet().coerceAtLeast(0)
                ContextCompat.getMainExecutor(context).execute {
                    onBackgroundQueueChanged(left)
                    if (!snapshot.backgroundProcessingEnabled) onCaptureUnlocked()
                }
            }
        }
    }


    private fun enqueueMultiFrameBurstProcessing(
        cap: ImageCapture,
        firstJpegBytes: ByteArray,
        firstRotationDegrees: Int,
        snapshot: FreshCamState,
        digitalExtraZoom: Float,
        capturedLocation: Location?,
        onCaptureUnlocked: () -> Unit,
        onBackgroundQueueChanged: (Int) -> Unit,
        onResult: (uriString: String?, message: String) -> Unit
    ) {
        val queueSize = pendingBgJobs.incrementAndGet()
        ContextCompat.getMainExecutor(context).execute {
            onBackgroundQueueChanged(queueSize)
        }

        val extraTarget = 2
        val extraFrames = java.util.Collections.synchronizedList(mutableListOf<Pair<ByteArray, Int>>())
        val extraLatch = java.util.concurrent.CountDownLatch(extraTarget)

        fun triggerExtraFrame(index: Int) {
            if (index >= extraTarget) return
            mainHandler.postDelayed({
                try {
                    cap.takePicture(
                        backgroundProcessor,
                        object : ImageCapture.OnImageCapturedCallback() {
                            override fun onCaptureSuccess(proxy: ImageProxy) {
                                try {
                                    if (proxy.format == ImageFormat.JPEG) {
                                        val buf = proxy.planes[0].buffer
                                        val arr = ByteArray(buf.remaining())
                                        buf.get(arr)
                                        extraFrames.add(arr to proxy.imageInfo.rotationDegrees)
                                    }
                                } catch (_: Throwable) {
                                } finally {
                                    try { proxy.close() } catch (_: Throwable) {}
                                    extraLatch.countDown()
                                    if (index + 1 < extraTarget) {
                                        triggerExtraFrame(index + 1)
                                    }
                                }
                            }

                            override fun onError(exception: ImageCaptureException) {
                                extraLatch.countDown()
                                if (index + 1 < extraTarget) {
                                    triggerExtraFrame(index + 1)
                                }
                            }
                        }
                    )
                } catch (_: Throwable) {
                    extraLatch.countDown()
                }
            }, 90L)
        }

        triggerExtraFrame(0)

        backgroundProcessor.execute {
            var mergedSource: Bitmap? = null
            var resultBmp: Bitmap? = null
            try {
                extraLatch.await(1800L, java.util.concurrent.TimeUnit.MILLISECONDS)

                val exifMap = extractExifMapFromBytes(firstJpegBytes)
                val allPayloads = mutableListOf(firstJpegBytes to firstRotationDegrees)
                allPayloads.addAll(extraFrames)

                val decodedList = mutableListOf<Bitmap>()
                for ((bytes, rot) in allPayloads.take(3)) {
                    val rawBmp = decodeBoundedBitmap(bytes, maxSide = 4000) ?: continue
                    val rotBmp = rotate(rawBmp, rot)
                    if (rotBmp !== rawBmp && !rawBmp.isRecycled) rawBmp.recycle()
                    if (decodedList.isNotEmpty()) {
                        val refW = decodedList.first().width
                        val refH = decodedList.first().height
                        if (rotBmp.width != refW || rotBmp.height != refH) {
                            val scaled = Bitmap.createScaledBitmap(rotBmp, refW, refH, true)
                            if (scaled !== rotBmp && !rotBmp.isRecycled) rotBmp.recycle()
                            decodedList.add(scaled)
                            continue
                        }
                    }
                    decodedList.add(rotBmp)
                }

                if (decodedList.isEmpty()) {
                    ContextCompat.getMainExecutor(context).execute {
                        onResult(null, "Errore decodifica raffica Multi-Frame")
                    }
                    return@execute
                }

                val isZoomOrTele = snapshot.displayZoom >= 3.45f || snapshot.activeLens == LensType.TELE_50MP
                val smartRes = if (decodedList.size > 1) {
                    rawEngine.mergeSmartBurstWithHighlights(decodedList, isTeleOrZoom = isZoomOrTele)
                } else {
                    RawMultiFrameEngine.SmartBurstResult(
                        bitmap = decodedList.first(),
                        usedFrames = 1,
                        rejectedFrames = 0,
                        diagSummary = "MF=1/1"
                    )
                }
                val usedCount = smartRes.usedFrames
                mergedSource = smartRes.bitmap
                Log.i(
                    "Reno14FreshCam",
                    "Diag v41 | zoom=${String.format(Locale.US, "%.1fx", snapshot.displayZoom)} lens=${snapshot.activeLens} ai=${snapshot.aiPreset.name} ${smartRes.diagSummary}"
                )

                for (bmp in decodedList) {
                    if (bmp !== mergedSource && !bmp.isRecycled) bmp.recycle()
                }

                val outcome = neuralEngine.processSingleFrame(
                    sourceFrame = mergedSource,
                    rotationDegrees = 0,
                    profile = snapshot.profile,
                    profileIntensity = snapshot.profileIntensity,
                    brightnessBoost = snapshot.brightnessBoost,
                    aiPreset = snapshot.aiPreset,
                    activeHardwareExtension = snapshot.activeHardwareExtension,
                    activeLens = snapshot.activeLens,
                    displayZoom = snapshot.displayZoom,
                    digitalExtraZoom = digitalExtraZoom,
                    cloudEndpointUrl = snapshot.cloudEndpointUrl,
                    cloudApiKey = snapshot.cloudApiKey,
                    postSavePolish = snapshot.postSavePolishEnabled
                )

                resultBmp = outcome.bitmap
                if (resultBmp !== mergedSource && !mergedSource.isRecycled) {
                    mergedSource.recycle()
                    mergedSource = null
                }

                val uri = saveBitmapAsLightweightJpeg(
                    bitmap = resultBmp,
                    snapshot = snapshot,
                    rawMeta = null,
                    exifMap = exifMap,
                    capturedLocation = capturedLocation
                )

                val gpsNote = if (capturedLocation != null) " · GPS" else ""
                val mfTag = if (usedCount > 1) "MF ${usedCount}x(sc:${smartRes.rejectedFrames}) + " else ""
                val msg = if (uri != null) {
                    "Salvata: $mfTag${outcome.modeApplied}$gpsNote"
                } else {
                    "Errore salvataggio in Galleria"
                }

                ContextCompat.getMainExecutor(context).execute {
                    onResult(uri, msg)
                }
            } catch (t: Throwable) {
                Log.e("Reno14FreshCam", "Errore Multi-Frame v40", t)
                ContextCompat.getMainExecutor(context).execute {
                    onResult(null, "Errore Multi-Frame: ${t.localizedMessage}")
                }
            } finally {
                try {
                    if (mergedSource != null && !mergedSource.isRecycled) mergedSource.recycle()
                    if (resultBmp != null && !resultBmp.isRecycled) resultBmp.recycle()
                } catch (_: Throwable) {
                }
                val left = pendingBgJobs.decrementAndGet().coerceAtLeast(0)
                ContextCompat.getMainExecutor(context).execute {
                    onBackgroundQueueChanged(left)
                }
            }
        }
    }

    private fun enqueueFastSingleFrameProcessing(
        jpegBytes: ByteArray?,
        fallbackBmp: Bitmap?,
        rotationDegrees: Int,
        snapshot: FreshCamState,
        digitalExtraZoom: Float,
        capturedLocation: Location?,
        onCaptureUnlocked: () -> Unit,
        onBackgroundQueueChanged: (Int) -> Unit,
        onResult: (uriString: String?, message: String) -> Unit
    ) {
        val queueSize = pendingBgJobs.incrementAndGet()
        ContextCompat.getMainExecutor(context).execute {
            onBackgroundQueueChanged(queueSize)
        }

        backgroundProcessor.execute {
            var decodedBmp: Bitmap? = null
            var resultBmp: Bitmap? = null
            try {
                val exifMap = if (jpegBytes != null) extractExifMapFromBytes(jpegBytes) else emptyMap()
                decodedBmp = if (jpegBytes != null) {
                    decodeBoundedBitmap(jpegBytes, maxSide = 4400)
                } else {
                    fallbackBmp
                }

                if (decodedBmp == null) {
                    ContextCompat.getMainExecutor(context).execute {
                        onResult(null, "Errore decodifica foto")
                    }
                    return@execute
                }

                val outcome = if (snapshot.captureFormat == CaptureFormat.RAW) {
                    val rotated = rotate(decodedBmp, rotationDegrees)
                    if (rotated !== decodedBmp && !decodedBmp.isRecycled) decodedBmp.recycle()
                    decodedBmp = rotated
                    val out = snapshot.profile.applyToBitmap(
                        source = decodedBmp,
                        strength = 0.0f,
                        brightnessBoost = snapshot.brightnessBoost
                    )
                    NeuralProcessResult(bitmap = out, modeApplied = "RAW")
                } else {
                    neuralEngine.processSingleFrame(
                        sourceFrame = decodedBmp,
                        rotationDegrees = rotationDegrees,
                        profile = snapshot.profile,
                        profileIntensity = snapshot.profileIntensity,
                        brightnessBoost = snapshot.brightnessBoost,
                        aiPreset = snapshot.aiPreset,
                        activeHardwareExtension = snapshot.activeHardwareExtension,
                        activeLens = snapshot.activeLens,
                        displayZoom = snapshot.displayZoom,
                        digitalExtraZoom = digitalExtraZoom,
                        cloudEndpointUrl = snapshot.cloudEndpointUrl,
                        cloudApiKey = snapshot.cloudApiKey,
                        postSavePolish = snapshot.postSavePolishEnabled
                    )
                }

                resultBmp = outcome.bitmap
                if (resultBmp !== decodedBmp && !decodedBmp.isRecycled) {
                    decodedBmp.recycle()
                    decodedBmp = null
                }

                val uri = saveBitmapAsLightweightJpeg(
                    bitmap = resultBmp,
                    snapshot = snapshot,
                    rawMeta = null,
                    exifMap = exifMap,
                    capturedLocation = capturedLocation
                )

                val gpsNote = if (capturedLocation != null) " · GPS" else ""
                val msg = if (uri != null) "Salvata: ${outcome.modeApplied}$gpsNote" else "Errore salvataggio in Galleria"

                ContextCompat.getMainExecutor(context).execute {
                    onResult(uri, msg)
                }
            } catch (t: Throwable) {
                Log.e("Reno14FreshCam", "Errore elaborazione foto GPU", t)
                val errText = t.localizedMessage ?: t.javaClass.simpleName
                ContextCompat.getMainExecutor(context).execute {
                    onResult(null, "Errore foto: $errText")
                }
            } finally {
                try {
                    if (decodedBmp != null && !decodedBmp.isRecycled) decodedBmp.recycle()
                    if (resultBmp != null && !resultBmp.isRecycled) resultBmp.recycle()
                } catch (_: Throwable) {
                }
                val left = pendingBgJobs.decrementAndGet().coerceAtLeast(0)
                ContextCompat.getMainExecutor(context).execute {
                    onBackgroundQueueChanged(left)
                    if (!snapshot.backgroundProcessingEnabled) onCaptureUnlocked()
                }
            }
        }
    }

    private fun saveBitmapAsLightweightJpeg(
        bitmap: Bitmap,
        snapshot: FreshCamState,
        rawMeta: RawBurstMeta?,
        exifMap: Map<String, String>,
        capturedLocation: Location?
    ): String? {
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss_SSS", Locale.ITALY).format(Date())
        val zoomTag = "${String.format(Locale.US, "%.1f", snapshot.displayZoom)}x"
        val name = "FreshCam_${snapshot.profile.id}_${zoomTag}_$stamp.jpg"

        val values = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, name)
            put(MediaStore.MediaColumns.MIME_TYPE, "image/jpeg")
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/Reno14FreshCam")
            }
        }

        val uri = context.contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
            ?: return null

        context.contentResolver.openOutputStream(uri)?.use { out ->
            bitmap.compress(Bitmap.CompressFormat.JPEG, snapshot.jpegQuality.coerceIn(85, 100), out)
        }

        try {
            context.contentResolver.openFileDescriptor(uri, "rw")?.use { pfd ->
                val exif = ExifInterface(pfd.fileDescriptor)
                for ((k, v) in exifMap) {
                    exif.setAttribute(k, v)
                }
                if (rawMeta != null) {
                    val nowExif = SimpleDateFormat("yyyy:MM:dd HH:mm:ss", Locale.US).format(Date())
                    exif.setAttribute(ExifInterface.TAG_MAKE, Build.MANUFACTURER)
                    exif.setAttribute(ExifInterface.TAG_MODEL, Build.MODEL)
                    exif.setAttribute(ExifInterface.TAG_DATETIME, nowExif)
                    exif.setAttribute(ExifInterface.TAG_DATETIME_ORIGINAL, nowExif)
                    rawMeta.iso?.let {
                        exif.setAttribute(ExifInterface.TAG_PHOTOGRAPHIC_SENSITIVITY, it.toString())
                    }
                    rawMeta.exposureTimeNs?.let { ns ->
                        val sec = ns / 1_000_000_000.0
                        exif.setAttribute(ExifInterface.TAG_EXPOSURE_TIME, String.format(Locale.US, "%.6f", sec))
                    }
                    rawMeta.aperture?.let { f ->
                        exif.setAttribute(ExifInterface.TAG_F_NUMBER, String.format(Locale.US, "%.2f", f))
                    }
                    rawMeta.focalLength?.let { fl ->
                        val num = (fl * 100f).roundToInt()
                        exif.setAttribute(ExifInterface.TAG_FOCAL_LENGTH, "$num/100")
                    }
                }
                exif.setAttribute(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL.toString())
                if (capturedLocation != null) {
                    exif.setGpsInfo(capturedLocation)
                }
                exif.saveAttributes()
            }
        } catch (e: Exception) {
            Log.w("Reno14FreshCam", "Scrittura EXIF parziale", e)
        }

        return uri.toString()
    }

    private fun saveDirectJpegBytes(
        jpegBytes: ByteArray,
        rotationDegrees: Int,
        snapshot: FreshCamState,
        capturedLocation: Location?,
        onResult: (uriString: String?, message: String) -> Unit
    ) {
        directSaveExecutor.execute {
            try {
                val stamp = SimpleDateFormat("yyyyMMdd_HHmmss_SSS", Locale.ITALY).format(Date())
                val zoomTag = "${String.format(Locale.US, "%.1f", snapshot.displayZoom)}x"
                val name = "FreshCam_${snapshot.profile.id}_${zoomTag}_$stamp.jpg"

                val values = ContentValues().apply {
                    put(MediaStore.MediaColumns.DISPLAY_NAME, name)
                    put(MediaStore.MediaColumns.MIME_TYPE, "image/jpeg")
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                        put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/Reno14FreshCam")
                    }
                }

                val uri = context.contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
                if (uri != null) {
                    context.contentResolver.openOutputStream(uri)?.use { out ->
                        out.write(jpegBytes)
                    }

                    try {
                        context.contentResolver.openFileDescriptor(uri, "rw")?.use { pfd ->
                            val exif = ExifInterface(pfd.fileDescriptor)
                            var modified = false
                            val currentOri = exif.getAttributeInt(
                                ExifInterface.TAG_ORIENTATION,
                                ExifInterface.ORIENTATION_UNDEFINED
                            )
                            if (rotationDegrees != 0 && (currentOri == ExifInterface.ORIENTATION_UNDEFINED || currentOri == ExifInterface.ORIENTATION_NORMAL)) {
                                val targetOri = when (rotationDegrees) {
                                    90 -> ExifInterface.ORIENTATION_ROTATE_90
                                    180 -> ExifInterface.ORIENTATION_ROTATE_180
                                    270 -> ExifInterface.ORIENTATION_ROTATE_270
                                    else -> ExifInterface.ORIENTATION_NORMAL
                                }
                                exif.setAttribute(ExifInterface.TAG_ORIENTATION, targetOri.toString())
                                modified = true
                            }
                            if (capturedLocation != null) {
                                exif.setGpsInfo(capturedLocation)
                                modified = true
                            }
                            if (modified) exif.saveAttributes()
                        }
                    } catch (e: Exception) {
                        Log.w("Reno14FreshCam", "Aggiornamento EXIF diretto parziale", e)
                    }

                    val label = "JPEG Diretto HQ"
                    val gpsNote = if (capturedLocation != null) " · GPS" else ""
                    ContextCompat.getMainExecutor(context).execute {
                        onResult(uri.toString(), "Salvata: $label$gpsNote")
                    }
                } else {
                    ContextCompat.getMainExecutor(context).execute {
                        onResult(null, "Errore salvataggio in Galleria")
                    }
                }
            } catch (t: Throwable) {
                Log.e("Reno14FreshCam", "Errore salvataggio diretto JPEG", t)
                ContextCompat.getMainExecutor(context).execute {
                    onResult(null, "Errore foto: ${t.localizedMessage}")
                }
            }
        }
    }

    @SuppressLint("MissingPermission")
    fun toggleVideo(
        state: FreshCamState,
        onRecording: (Boolean) -> Unit,
        onBanner: (String) -> Unit
    ) {
        val rec = activeRecording
        if (rec != null) {
            rec.stop()
            activeRecording = null
            onRecording(false)
            return
        }

        val vc = videoCapture ?: run {
            onBanner("Video non pronto")
            return
        }

        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.ITALY).format(Date())
        val name = "FreshCam_VID_${state.videoResolution.name}_$stamp.mp4"
        val values = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, name)
            put(MediaStore.MediaColumns.MIME_TYPE, "video/mp4")
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                put(MediaStore.Video.Media.RELATIVE_PATH, "Movies/Reno14FreshCam")
            }
        }

        val outOptBuilder = MediaStoreOutputOptions.Builder(
            context.contentResolver,
            MediaStore.Video.Media.EXTERNAL_CONTENT_URI
        ).setContentValues(values)

        if (state.locationTagEnabled) {
            getLastKnownLocation()?.let { loc ->
                outOptBuilder.setLocation(loc)
            }
        }

        activeRecording = vc.output.prepareRecording(context, outOptBuilder.build())
            .withAudioEnabled()
            .start(ContextCompat.getMainExecutor(context)) { event ->
                when (event) {
                    is VideoRecordEvent.Start -> {
                        onRecording(true)
                        onBanner("Video ${state.videoResolution.label} avviato (OIS+EIS)")
                    }
                    is VideoRecordEvent.Finalize -> {
                        onRecording(false)
                        if (event.hasError()) onBanner("Errore video") else onBanner("Video salvato: $name")
                    }
                }
            }
    }

    private fun proxyToBitmap(image: ImageProxy): Bitmap {
        val yBuf = image.planes[0].buffer
        val uBuf = image.planes[1].buffer
        val vBuf = image.planes[2].buffer

        val ySz = yBuf.remaining()
        val uSz = uBuf.remaining()
        val vSz = vBuf.remaining()

        val nv21 = ByteArray(ySz + uSz + vSz)
        yBuf.get(nv21, 0, ySz)
        vBuf.get(nv21, ySz, vSz)
        uBuf.get(nv21, ySz + vSz, uSz)

        val yuv = YuvImage(nv21, ImageFormat.NV21, image.width, image.height, null)
        val out = ByteArrayOutputStream()
        yuv.compressToJpeg(Rect(0, 0, image.width, image.height), 98, out)
        val bytes = out.toByteArray()
        return BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
    }

    private fun rotate(bmp: Bitmap, degrees: Int): Bitmap {
        if (degrees == 0) return bmp
        val m = Matrix().apply { postRotate(degrees.toFloat()) }
        return Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, m, true)
    }
}
