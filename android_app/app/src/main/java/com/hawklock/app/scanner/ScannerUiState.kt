package com.hawklock.app.scanner

import uniffi.hawk_lock_core.Detection

/**
 * Immutable UI state rendered by the HawkLock Compose screen.
 */
data class ScannerUiState(
    val query: String = "",
    val threshold: Float = 0.45f,
    val isScanning: Boolean = false,
    val hasCameraPermission: Boolean = false,
    val isInitializing: Boolean = true,
    val isModelLoaded: Boolean = false,
    val isClipReady: Boolean = false,
    val nativeLibraryReady: Boolean = false,
    val detections: List<Detection> = emptyList(),
    val frameWidth: Int = 0,
    val frameHeight: Int = 0,
    val rotationDegrees: Int = 0,
    val isLocked: Boolean = false,
    val lockedLabel: String? = null,
    val zoomRatio: Float = 1.0f,
    val inferenceMs: Long = 0L,
    val errorBanner: String? = null,
)
