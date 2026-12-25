package com.hawklock.app

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.animation.core.FastOutSlowInEasing
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.hawklock.app.scanner.AutoZoomController
import com.hawklock.app.scanner.HawkLockAnalyzer
import com.hawklock.app.scanner.ScannerUiState
import com.hawklock.app.ui.DetectionOverlay
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.update
import uniffi.hawk_lock_core.initModel
import uniffi.hawk_lock_core.isClipVerifierReady
import uniffi.hawk_lock_core.lastInitError
import uniffi.hawk_lock_core.resetTracker
import java.io.File
import java.util.concurrent.Executors

/**
 * HawkLock MVP Activity:
 * - Initializes Rust core (`initModel`) with graceful Mock Mode fallback.
 * - Manages CAMERA runtime permission with an inline status banner.
 * - Wires CameraX `PreviewView` + non-blocking `ImageAnalysis` (`STRATEGY_KEEP_ONLY_LATEST`).
 * - Renders `DetectionOverlay` Canvas and drives smooth `AutoZoomController`.
 */
class MainActivity : ComponentActivity() {

    private val uiState = MutableStateFlow(ScannerUiState())
    private val autoZoomController = AutoZoomController()
    private val analysisExecutor = Executors.newSingleThreadExecutor()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val granted = ContextCompat.checkSelfPermission(
            this,
            Manifest.permission.CAMERA,
        ) == PackageManager.PERMISSION_GRANTED
        uiState.update { it.copy(hasCameraPermission = granted) }

        initializeRustCore()

        setContent {
            MaterialTheme {
                Surface(modifier = Modifier.fillMaxSize(), color = Color.Black) {
                    HawkLockScreen(
                        uiStateFlow = uiState,
                        autoZoomController = autoZoomController,
                        analysisExecutor = analysisExecutor,
                        onPermissionResult = { isGranted ->
                            uiState.update { it.copy(hasCameraPermission = isGranted) }
                        },
                    )
                }
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        analysisExecutor.shutdown()
    }

    private fun initializeRustCore() {
        analysisExecutor.execute {
            val modelFile = resolveModelFiles()
            try {
                val loaded = initModel(modelFile.absolutePath)
                val clipReady = loaded && isClipVerifierReady()
                val initErr = if (loaded) null else runCatching { lastInitError() }.getOrNull()?.takeIf { it.isNotBlank() }
                uiState.update {
                    it.copy(
                        isInitializing = false,
                        nativeLibraryReady = true,
                        isModelLoaded = loaded,
                        isClipReady = clipReady,
                        errorBanner = initErr,
                    )
                }
            } catch (t: Throwable) {
                uiState.update {
                    it.copy(
                        isInitializing = false,
                        nativeLibraryReady = false,
                        isModelLoaded = false,
                        isClipReady = false,
                        errorBanner = "Rust core unavailable: ${t.message ?: t::class.java.simpleName}",
                    )
                }
            }
        }
    }

    /**
     * Copies bundled Phase 1 (YOLOv8n) and Phase 2 (MobileCLIP2) model assets into
     * app-private storage on first launch so Rust `ort` can load them by file path.
     * Any missing optional asset is skipped safely without crashing.
     */
    private fun resolveModelFiles(): File {
        val modelsDir = File(filesDir, "models").apply { mkdirs() }
        val assetNames = listOf(
            "yolov8s_oiv7.onnx",
            "oiv7_labels.txt",
            "yolov8n.onnx",
            "clip_image.onnx",
            "clip_text.onnx",
            "clip_tokenizer.json",
        )
        for (name in assetNames) {
            val target = File(modelsDir, name)
            if (target.isFile && target.length() > 0L) continue
            runCatching {
                assets.open("models/$name").use { input ->
                    target.outputStream().use { output ->
                        input.copyTo(output)
                    }
                }
            }
        }
        val oiv7 = File(modelsDir, "yolov8s_oiv7.onnx")
        return if (oiv7.isFile && oiv7.length() > 0L) oiv7 else File(modelsDir, "yolov8n.onnx")
    }
}

@Composable
private fun HawkLockScreen(
    uiStateFlow: MutableStateFlow<ScannerUiState>,
    autoZoomController: AutoZoomController,
    analysisExecutor: java.util.concurrent.ExecutorService,
    onPermissionResult: (Boolean) -> Unit,
) {
    val state by uiStateFlow.collectAsStateWithLifecycle()
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current

    var boundCamera by remember { mutableStateOf<Camera?>(null) }
    var debouncedQuery by remember { mutableStateOf("") }

    // Debounce query edits (450 ms) so half-typed words ("b", "bàn ph") never trigger CLIP text runs.
    LaunchedEffect(state.query) {
        val trimmed = state.query.trim()
        if (trimmed != debouncedQuery) {
            uiStateFlow.update {
                it.copy(
                    detections = emptyList(),
                    isLocked = false,
                    lockedLabel = null,
                )
            }
            if (state.nativeLibraryReady) {
                runCatching { resetTracker() }
            }
            if (trimmed.isEmpty()) {
                debouncedQuery = ""
            } else {
                delay(450L)
                debouncedQuery = trimmed
            }
        }
    }

    val permissionLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestPermission(),
    ) { granted ->
        onPermissionResult(granted)
    }

    LaunchedEffect(Unit) {
        if (!state.hasCameraPermission) {
            permissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    // Smoothly reset zoom, clear boxes & tracker state whenever scanning stops.
    LaunchedEffect(state.isScanning) {
        if (!state.isScanning) {
            if (state.nativeLibraryReady) {
                runCatching { resetTracker() }
            }
            val resetDecision = autoZoomController.reset()
            uiStateFlow.update {
                it.copy(
                    detections = emptyList(),
                    isLocked = false,
                    lockedLabel = null,
                    zoomRatio = resetDecision.targetZoomRatio,
                    inferenceMs = 0L,
                )
            }
        }
    }

    Box(modifier = Modifier.fillMaxSize()) {
        if (state.hasCameraPermission) {
            CameraPreviewWithAnalyzer(
                lifecycleOwner = lifecycleOwner,
                analysisExecutor = analysisExecutor,
                uiStateFlow = uiStateFlow,
                debouncedQueryProvider = { debouncedQuery },
                autoZoomController = autoZoomController,
                onCameraBound = { camera -> boundCamera = camera },
            )

            DetectionOverlay(
                detections = state.detections,
                frameWidth = state.frameWidth,
                frameHeight = state.frameHeight,
                rotationDegrees = state.rotationDegrees,
                isLocked = state.isLocked,
            )
        } else {
            // Permission denied fallback view
            Column(
                modifier = Modifier
                    .fillMaxSize()
                    .background(Color(0xFF0F172A))
                    .padding(24.dp),
                verticalArrangement = Arrangement.Center,
                horizontalAlignment = Alignment.CenterHorizontally,
            ) {
                Text(
                    text = "Camera permission is required to scan surroundings.",
                    color = Color.White,
                    style = MaterialTheme.typography.titleMedium,
                )
                Spacer(modifier = Modifier.height(16.dp))
                Button(onClick = { permissionLauncher.launch(Manifest.permission.CAMERA) }) {
                    Text(text = "Grant Camera Permission")
                }
            }
        }

        // Top status banner (permission / missing model / mock mode / zoom state)
        StatusBanner(
            state = state,
            modifier = Modifier
                .align(Alignment.TopCenter)
                .fillMaxWidth()
                .padding(horizontal = 12.dp, vertical = 16.dp),
        )

        // Bottom controls: query input + Start/Stop Scan toggle
        ControlBar(
            state = state,
            onQueryChange = { newQuery ->
                uiStateFlow.update { it.copy(query = newQuery) }
            },
            onToggleScan = {
                uiStateFlow.update { current ->
                    val nextScanning = !current.isScanning
                    current.copy(isScanning = nextScanning)
                }
            },
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .fillMaxWidth()
                .padding(12.dp),
        )
    }
}

@Composable
private fun CameraPreviewWithAnalyzer(
    lifecycleOwner: androidx.lifecycle.LifecycleOwner,
    analysisExecutor: java.util.concurrent.ExecutorService,
    uiStateFlow: MutableStateFlow<ScannerUiState>,
    debouncedQueryProvider: () -> String,
    autoZoomController: AutoZoomController,
    onCameraBound: (Camera) -> Unit,
) {
    val context = LocalContext.current
    val previewView = remember {
        PreviewView(context).apply {
            scaleType = PreviewView.ScaleType.FILL_CENTER
        }
    }

    val analyzer = remember {
        HawkLockAnalyzer(
            isScanningProvider = { uiStateFlow.value.isScanning && uiStateFlow.value.nativeLibraryReady },
            queryProvider = { debouncedQueryProvider() },
            thresholdProvider = { uiStateFlow.value.threshold },
            onResult = { result ->
                val mainExecutor = ContextCompat.getMainExecutor(context)
                mainExecutor.execute {
                    if (!uiStateFlow.value.isScanning) return@execute
                    // Discard stale inference frames from a previous query while the user was typing.
                    if (result.query != debouncedQueryProvider()) return@execute
                    val decision = autoZoomController.update(
                        detections = result.detections,
                        nowMs = result.timestampMs,
                    )
                    uiStateFlow.update { current ->
                        current.copy(
                            detections = result.detections,
                            frameWidth = result.frameWidth,
                            frameHeight = result.frameHeight,
                            rotationDegrees = result.rotationDegrees,
                            isLocked = decision.isLocked,
                            lockedLabel = decision.lockedDetection?.label
                                ?: if (decision.isLocked) current.lockedLabel ?: result.query else null,
                            zoomRatio = decision.targetZoomRatio,
                            inferenceMs = result.inferenceMs,
                        )
                    }
                }
            },
            onError = { err ->
                uiStateFlow.update {
                    it.copy(errorBanner = "Inference error: ${err.message ?: err::class.java.simpleName}")
                }
            },
        )
    }

    var cameraRef by remember { mutableStateOf<Camera?>(null) }
    val targetZoom = uiStateFlow.collectAsStateWithLifecycle().value.zoomRatio
    val animatedZoom by animateFloatAsState(
        targetValue = targetZoom,
        animationSpec = tween(durationMillis = 350, easing = FastOutSlowInEasing),
        label = "hawkLockSmoothZoom",
    )

    LaunchedEffect(animatedZoom, cameraRef) {
        val cam = cameraRef ?: return@LaunchedEffect
        val maxHw = cam.cameraInfo.zoomState.value?.maxZoomRatio ?: 2.5f
        val clamped = animatedZoom.coerceIn(1.0f, minOf(2.5f, maxHw))
        cam.cameraControl.setZoomRatio(clamped)
    }

    DisposableEffect(lifecycleOwner) {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(context)
        val listener = Runnable {
            val cameraProvider = cameraProviderFuture.get()
            val preview = Preview.Builder().build().apply {
                surfaceProvider = previewView.surfaceProvider
            }
            val analysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()
                .apply {
                    setAnalyzer(analysisExecutor, analyzer)
                }

            try {
                cameraProvider.unbindAll()
                val camera = cameraProvider.bindToLifecycle(
                    lifecycleOwner,
                    CameraSelector.DEFAULT_BACK_CAMERA,
                    preview,
                    analysis,
                )
                cameraRef = camera
                onCameraBound(camera)
            } catch (t: Throwable) {
                uiStateFlow.update {
                    it.copy(errorBanner = "Camera bind failed: ${t.message ?: t::class.java.simpleName}")
                }
            }
        }
        cameraProviderFuture.addListener(listener, ContextCompat.getMainExecutor(context))

        onDispose {
            runCatching { cameraProviderFuture.get().unbindAll() }
        }
    }

    AndroidView(
        factory = { previewView },
        modifier = Modifier.fillMaxSize(),
    )
}

@Composable
private fun StatusBanner(
    state: ScannerUiState,
    modifier: Modifier = Modifier,
) {
    val latencySuffix = if (state.isScanning && state.inferenceMs > 0L) "  |  ${state.inferenceMs}ms" else ""
    val (bgColor, message) = when {
        !state.hasCameraPermission ->
            Color(0xCC991B1B) to "Camera permission denied — tap Grant Permission to scan"
        state.errorBanner != null ->
            Color(0xCC991B1B) to state.errorBanner
        state.isInitializing ->
            Color(0xCC334155) to "Loading AI models..."
        !state.isModelLoaded ->
            Color(0xCCB45309) to "No .onnx model found — Mock Mode active  |  Zoom %.2fx$latencySuffix".format(state.zoomRatio)
        state.isLocked ->
            Color(0xCC166534) to "LOCKED: ${state.lockedLabel.orEmpty()}  |  Zoom %.2fx$latencySuffix".format(state.zoomRatio)
        state.isClipReady ->
            Color(0xCC0F766E) to "ONNX + CLIP Ready  |  Zoom %.2fx$latencySuffix".format(state.zoomRatio)
        else ->
            Color(0xCC1E293B) to "ONNX Ready  |  Zoom %.2fx$latencySuffix".format(state.zoomRatio)
    }

    Surface(
        color = bgColor,
        shape = RoundedCornerShape(10.dp),
        modifier = modifier,
    ) {
        Text(
            text = message,
            color = Color.White,
            style = MaterialTheme.typography.bodyMedium,
            fontWeight = FontWeight.Medium,
            modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp),
        )
    }
}

@Composable
private fun ControlBar(
    state: ScannerUiState,
    onQueryChange: (String) -> Unit,
    onToggleScan: () -> Unit,
    modifier: Modifier = Modifier,
) {
    Surface(
        color = Color(0xD90F172A),
        shape = RoundedCornerShape(14.dp),
        modifier = modifier,
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(10.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            OutlinedTextField(
                value = state.query,
                onValueChange = onQueryChange,
                placeholder = { Text("VD: chai nước, chuột đen, red cup") },
                singleLine = true,
                colors = OutlinedTextFieldDefaults.colors(
                    focusedTextColor = Color.White,
                    unfocusedTextColor = Color.White,
                    focusedBorderColor = Color(0xFF38BDF8),
                    unfocusedBorderColor = Color(0xFF64748B),
                    focusedPlaceholderColor = Color(0xFF94A3B8),
                    unfocusedPlaceholderColor = Color(0xFF94A3B8),
                ),
                modifier = Modifier.weight(1f),
            )

            Button(
                onClick = onToggleScan,
                enabled = state.hasCameraPermission && state.query.isNotBlank(),
                colors = ButtonDefaults.buttonColors(
                    containerColor = if (state.isScanning) Color(0xFFDC2626) else Color(0xFF2563EB),
                ),
            ) {
                Text(text = if (state.isScanning) "Stop" else "Scan")
            }
        }
    }
}
