package com.hawklock.app.scanner

import uniffi.hawk_lock_core.Detection
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.sqrt

/**
 * Decision emitted by [AutoZoomController] for each analyzed frame.
 */
data class ZoomDecision(
    val isLocked: Boolean,
    val lockedDetection: Detection?,
    val targetZoomRatio: Float,
    val shouldApplyZoom: Boolean,
)

/**
 * Anti-jitter auto-zoom state machine.
 *
 * Guardrails (per docs/SPEC.md & AGENTS.md):
 * - Lock-on requires `score >= 0.45f` across 3 consecutive frames.
 * - `zoomRatio` is clamped to `1.0f..2.5f` (and hardware `maxHardwareZoom`).
 * - Applies deadband hysteresis + 800 ms cooldown between zoom adjustments.
 * - Smoothly resets to `1.0f` after sustained target loss (`missedFramesToReset`).
 */
class AutoZoomController(
    private val minLockScore: Float = 0.45f,
    private val requiredConsecutiveFrames: Int = 3,
    private val minZoom: Float = 1.0f,
    private val maxZoom: Float = 2.5f,
    private val cooldownMs: Long = 800L,
    private val zoomDeadband: Float = 0.12f,
    private val centerDeadband: Float = 0.06f,
    private val missedFramesToReset: Int = 8,
) {
    private var consecutiveHits = 0
    private var consecutiveMisses = 0
    private var isLocked = false

    private var appliedZoom = minZoom
    private var lastAppliedCenterX = 0.5f
    private var lastAppliedCenterY = 0.5f
    private var lastZoomChangeAtMs = 0L

    /**
     * Evaluates the best detection for the current frame and returns whether
     * the camera zoom ratio should be updated.
     */
    fun update(
        detections: List<Detection>,
        nowMs: Long,
        maxHardwareZoom: Float = maxZoom,
    ): ZoomDecision {
        val effectiveMaxZoom = max(minZoom, minOf(maxZoom, maxHardwareZoom))
        val best = detections
            .filter { it.score >= minLockScore }
            .maxByOrNull { it.score }

        if (best == null) {
            consecutiveHits = 0
            consecutiveMisses += 1

            if (consecutiveMisses >= missedFramesToReset) {
                isLocked = false
                if (abs(appliedZoom - minZoom) > 0.02f && (nowMs - lastZoomChangeAtMs >= cooldownMs || lastZoomChangeAtMs == 0L)) {
                    appliedZoom = minZoom
                    lastAppliedCenterX = 0.5f
                    lastAppliedCenterY = 0.5f
                    lastZoomChangeAtMs = nowMs
                    return ZoomDecision(
                        isLocked = false,
                        lockedDetection = null,
                        targetZoomRatio = minZoom,
                        shouldApplyZoom = true,
                    )
                }
            }

            return ZoomDecision(
                isLocked = isLocked,
                lockedDetection = null,
                targetZoomRatio = appliedZoom,
                shouldApplyZoom = false,
            )
        }

        consecutiveMisses = 0
        consecutiveHits += 1

        if (consecutiveHits < requiredConsecutiveFrames) {
            return ZoomDecision(
                isLocked = false,
                lockedDetection = null,
                targetZoomRatio = appliedZoom,
                shouldApplyZoom = false,
            )
        }

        isLocked = true
        val boxW = (best.x2 - best.x1).coerceIn(0.01f, 1.0f)
        val boxH = (best.y2 - best.y1).coerceIn(0.01f, 1.0f)
        val area = (boxW * boxH).coerceIn(0.0001f, 1.0f)
        val centerX = (best.x1 + best.x2) * 0.5f
        val centerY = (best.y1 + best.y2) * 0.5f

        // Aim for target occupying ~35% of frame width/height; smaller targets zoom closer up to 2.5x.
        val desiredRatio = (0.55f / sqrt(area)).coerceIn(minZoom, effectiveMaxZoom)
        // Exponential smoothing so zoom steps feel natural rather than snapping.
        val smoothedZoom = (appliedZoom * 0.45f + desiredRatio * 0.55f).coerceIn(minZoom, effectiveMaxZoom)

        val zoomDelta = abs(smoothedZoom - appliedZoom)
        val centerDelta = max(abs(centerX - lastAppliedCenterX), abs(centerY - lastAppliedCenterY))
        val cooldownElapsed = lastZoomChangeAtMs == 0L || (nowMs - lastZoomChangeAtMs) >= cooldownMs

        val shouldUpdate = cooldownElapsed && (zoomDelta >= zoomDeadband || (centerDelta >= centerDeadband && zoomDelta >= 0.05f))

        if (shouldUpdate) {
            appliedZoom = smoothedZoom
            lastAppliedCenterX = centerX
            lastAppliedCenterY = centerY
            lastZoomChangeAtMs = nowMs
        }

        return ZoomDecision(
            isLocked = true,
            lockedDetection = best,
            targetZoomRatio = appliedZoom,
            shouldApplyZoom = shouldUpdate,
        )
    }

    /**
     * Resets lock state and requests zoom return to `1.0f`.
     */
    fun reset(): ZoomDecision {
        consecutiveHits = 0
        consecutiveMisses = 0
        isLocked = false
        val needsReset = abs(appliedZoom - minZoom) > 0.01f
        appliedZoom = minZoom
        lastAppliedCenterX = 0.5f
        lastAppliedCenterY = 0.5f
        lastZoomChangeAtMs = 0L
        return ZoomDecision(
            isLocked = false,
            lockedDetection = null,
            targetZoomRatio = minZoom,
            shouldApplyZoom = needsReset,
        )
    }
}
