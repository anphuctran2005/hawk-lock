package com.hawklock.app.scanner

import uniffi.hawk_lock_core.Detection
import kotlin.math.max
import kotlin.math.min

/**
 * Mapped bounding box in screen/Canvas pixel coordinates.
 */
data class MappedDetection(
    val label: String,
    val score: Float,
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
)

/**
 * Transforms normalized `[0..1]` detections from CameraX sensor frame space
 * through `rotationDegrees` and `PreviewView` `FILL_CENTER` (center-crop) scaling
 * into Compose `Canvas` pixel coordinates.
 */
object CoordinateMapper {

    /**
     * Rotates normalized `[x1, y1, x2, y2]` coordinates clockwise by `rotationDegrees`
     * (`0`, `90`, `180`, `270`).
     */
    fun rotateNormalizedBox(
        x1: Float,
        y1: Float,
        x2: Float,
        y2: Float,
        rotationDegrees: Int,
    ): FloatArray {
        val normRot = ((rotationDegrees % 360) + 360) % 360
        val (rx1, ry1, rx2, ry2) = when (normRot) {
            90 -> Quad(1f - y2, x1, 1f - y1, x2)
            180 -> Quad(1f - x2, 1f - y2, 1f - x1, 1f - y1)
            270 -> Quad(y1, 1f - x2, y2, 1f - x1)
            else -> Quad(x1, y1, x2, y2)
        }
        return floatArrayOf(
            min(rx1, rx2).coerceIn(0f, 1f),
            min(ry1, ry2).coerceIn(0f, 1f),
            max(rx1, rx2).coerceIn(0f, 1f),
            max(ry1, ry2).coerceIn(0f, 1f),
        )
    }

    /**
     * Maps a list of raw sensor-frame detections onto a `FILL_CENTER` overlay canvas.
     */
    fun mapToCanvas(
        detections: List<Detection>,
        frameWidth: Int,
        frameHeight: Int,
        rotationDegrees: Int,
        canvasWidth: Float,
        canvasHeight: Float,
    ): List<MappedDetection> {
        if (detections.isEmpty() || frameWidth <= 0 || frameHeight <= 0 || canvasWidth <= 0f || canvasHeight <= 0f) {
            return emptyList()
        }

        val normRot = ((rotationDegrees % 360) + 360) % 360
        val uprightW = if (normRot == 90 || normRot == 270) frameHeight.toFloat() else frameWidth.toFloat()
        val uprightH = if (normRot == 90 || normRot == 270) frameWidth.toFloat() else frameHeight.toFloat()

        // PreviewView.ScaleType.FILL_CENTER scales uniformly to fill both dimensions, cropping overflow symmetrically.
        val scale = max(canvasWidth / uprightW, canvasHeight / uprightH)
        val scaledW = uprightW * scale
        val scaledH = uprightH * scale
        val offsetX = (canvasWidth - scaledW) * 0.5f
        val offsetY = (canvasHeight - scaledH) * 0.5f

        return detections.map { det ->
            val rot = rotateNormalizedBox(det.x1, det.y1, det.x2, det.y2, normRot)
            val left = (rot[0] * scaledW + offsetX).coerceIn(0f, canvasWidth)
            val top = (rot[1] * scaledH + offsetY).coerceIn(0f, canvasHeight)
            val right = (rot[2] * scaledW + offsetX).coerceIn(0f, canvasWidth)
            val bottom = (rot[3] * scaledH + offsetY).coerceIn(0f, canvasHeight)
            MappedDetection(
                label = det.label,
                score = det.score,
                left = min(left, right),
                top = min(top, bottom),
                right = max(left, right),
                bottom = max(top, bottom),
            )
        }
    }

    private data class Quad(val a: Float, val b: Float, val c: Float, val d: Float)
}
