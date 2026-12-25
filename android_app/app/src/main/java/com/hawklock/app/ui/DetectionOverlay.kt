package com.hawklock.app.ui

import android.graphics.Paint
import android.graphics.Typeface
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.drawscope.drawIntoCanvas
import androidx.compose.ui.graphics.nativeCanvas
import com.hawklock.app.scanner.CoordinateMapper
import uniffi.hawk_lock_core.Detection
import kotlin.math.min

/**
 * Full-screen overlay drawing mapped bounding boxes, confidence labels,
 * and a corner lock reticle on the strongest locked detection.
 */
@Composable
fun DetectionOverlay(
    detections: List<Detection>,
    frameWidth: Int,
    frameHeight: Int,
    rotationDegrees: Int,
    isLocked: Boolean,
    modifier: Modifier = Modifier,
) {
    val labelPaint = remember {
        Paint().apply {
            color = android.graphics.Color.WHITE
            textSize = 36f
            typeface = Typeface.DEFAULT_BOLD
            isAntiAlias = true
        }
    }
    val labelBgPaint = remember {
        Paint().apply {
            color = android.graphics.Color.argb(190, 15, 23, 42)
            style = Paint.Style.FILL
        }
    }

    Canvas(modifier = modifier.fillMaxSize()) {
        val mapped = CoordinateMapper.mapToCanvas(
            detections = detections,
            frameWidth = frameWidth,
            frameHeight = frameHeight,
            rotationDegrees = rotationDegrees,
            canvasWidth = size.width,
            canvasHeight = size.height,
        )

        mapped.forEachIndexed { index, box ->
            val isPrimaryLocked = isLocked && index == 0
            val strokeColor = if (isPrimaryLocked) Color(0xFF22C55E) else Color(0xFF38BDF8)
            val boxW = (box.right - box.left).coerceAtLeast(1f)
            val boxH = (box.bottom - box.top).coerceAtLeast(1f)

            // Main bounding box
            drawRect(
                color = strokeColor,
                topLeft = Offset(box.left, box.top),
                size = Size(boxW, boxH),
                style = Stroke(width = if (isPrimaryLocked) 6f else 4f),
            )

            // Lock reticle (corner brackets + center crosshair) on locked primary target
            if (isPrimaryLocked) {
                val corner = min(boxW, boxH) * 0.22f
                val reticleStroke = 9f
                val accent = Color(0xFF4ADE80)

                // Top-left
                drawLine(accent, Offset(box.left, box.top), Offset(box.left + corner, box.top), reticleStroke)
                drawLine(accent, Offset(box.left, box.top), Offset(box.left, box.top + corner), reticleStroke)
                // Top-right
                drawLine(accent, Offset(box.right, box.top), Offset(box.right - corner, box.top), reticleStroke)
                drawLine(accent, Offset(box.right, box.top), Offset(box.right, box.top + corner), reticleStroke)
                // Bottom-left
                drawLine(accent, Offset(box.left, box.bottom), Offset(box.left + corner, box.bottom), reticleStroke)
                drawLine(accent, Offset(box.left, box.bottom), Offset(box.left, box.bottom - corner), reticleStroke)
                // Bottom-right
                drawLine(accent, Offset(box.right, box.bottom), Offset(box.right - corner, box.bottom), reticleStroke)
                drawLine(accent, Offset(box.right, box.bottom), Offset(box.right, box.bottom - corner), reticleStroke)

                // Center crosshair
                val cx = (box.left + box.right) * 0.5f
                val cy = (box.top + box.bottom) * 0.5f
                val cross = 16f
                drawLine(accent, Offset(cx - cross, cy), Offset(cx + cross, cy), 4f)
                drawLine(accent, Offset(cx, cy - cross), Offset(cx, cy + cross), 4f)
            }

            // Label + confidence badge
            val pct = (box.score * 100f).toInt().coerceIn(0, 100)
            val text = if (isPrimaryLocked) "LOCKED: ${box.label} $pct%" else "${box.label} $pct%"
            val textWidth = labelPaint.measureText(text)
            val textHeight = 44f
            val bgLeft = box.left.coerceIn(0f, (size.width - textWidth - 20f).coerceAtLeast(0f))
            val bgTop = (box.top - textHeight - 6f).coerceAtLeast(0f)

            drawIntoCanvas { canvas ->
                canvas.nativeCanvas.drawRect(
                    bgLeft,
                    bgTop,
                    bgLeft + textWidth + 20f,
                    bgTop + textHeight,
                    labelBgPaint,
                )
                canvas.nativeCanvas.drawText(
                    text,
                    bgLeft + 10f,
                    bgTop + textHeight - 12f,
                    labelPaint,
                )
            }
        }
    }
}
