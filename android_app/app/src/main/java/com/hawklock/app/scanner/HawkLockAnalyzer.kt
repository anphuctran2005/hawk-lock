package com.hawklock.app.scanner

import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import uniffi.hawk_lock_core.Detection
import uniffi.hawk_lock_core.detectFrame
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Snapshot of detections and frame geometry emitted after each completed Rust inference pass.
 */
data class FrameInferenceResult(
    val query: String,
    val detections: List<Detection>,
    val frameWidth: Int,
    val frameHeight: Int,
    val rotationDegrees: Int,
    val inferenceMs: Long,
    val timestampMs: Long,
)

/**
 * Non-blocking CameraX [ImageAnalysis.Analyzer].
 *
 * Drops incoming frames immediately via [AtomicBoolean] whenever Rust inference is busy
 * so CameraX never stalls or builds latency. Expects `OUTPUT_IMAGE_FORMAT_RGBA_8888`.
 */
class HawkLockAnalyzer(
    private val isScanningProvider: () -> Boolean,
    private val queryProvider: () -> String,
    private val thresholdProvider: () -> Float,
    private val onResult: (FrameInferenceResult) -> Unit,
    private val onError: (Throwable) -> Unit,
) : ImageAnalysis.Analyzer {

    private val isBusy = AtomicBoolean(false)

    override fun analyze(imageProxy: ImageProxy) {
        if (!isScanningProvider()) {
            imageProxy.close()
            return
        }

        val query = queryProvider().trim()
        if (query.isEmpty()) {
            imageProxy.close()
            return
        }

        // Drop incoming frame if a previous inference pass is still running.
        if (!isBusy.compareAndSet(false, true)) {
            imageProxy.close()
            return
        }

        try {
            val width = imageProxy.width
            val height = imageProxy.height
            val rotation = imageProxy.imageInfo.rotationDegrees
            val rgbaBytes = extractTightlyPackedRgba(imageProxy)

            val startNs = System.nanoTime()
            val detections = detectFrame(
                frameBytes = rgbaBytes,
                width = width.toUInt(),
                height = height.toUInt(),
                query = query,
                threshold = thresholdProvider(),
            )
            val elapsedMs = (System.nanoTime() - startNs) / 1_000_000L

            onResult(
                FrameInferenceResult(
                    query = query,
                    detections = detections,
                    frameWidth = width,
                    frameHeight = height,
                    rotationDegrees = rotation,
                    inferenceMs = elapsedMs,
                    timestampMs = System.currentTimeMillis(),
                )
            )
        } catch (t: Throwable) {
            onError(t)
        } finally {
            isBusy.set(false)
            imageProxy.close()
        }
    }

    /**
     * Copies plane 0 from an `RGBA_8888` [ImageProxy] into a tightly packed `width * height * 4`
     * byte array, stripping any row-stride padding bytes added by the camera hardware.
     */
    private fun extractTightlyPackedRgba(imageProxy: ImageProxy): ByteArray {
        val plane = imageProxy.planes[0]
        val buffer = plane.buffer
        buffer.rewind()

        val width = imageProxy.width
        val height = imageProxy.height
        val rowStride = plane.rowStride
        val rowBytes = width * 4
        val output = ByteArray(rowBytes * height)

        if (rowStride == rowBytes) {
            buffer.get(output, 0, output.size)
        } else {
            val rowScratch = ByteArray(rowStride)
            for (y in 0 until height) {
                val remaining = buffer.remaining()
                val toRead = minOf(rowStride, remaining)
                buffer.get(rowScratch, 0, toRead)
                System.arraycopy(rowScratch, 0, output, y * rowBytes, minOf(rowBytes, toRead))
            }
        }
        return output
    }
}
