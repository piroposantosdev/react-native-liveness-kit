import { GestureType, type HeadPose, type Landmark } from '../types';

/**
 * Pure, stateless geometric analysis of **MediaPipe Face Mesh** landmarks
 * (the bundled `face_landmarks.onnx`, 468 dense points).
 *
 * Unlike the previous InsightFace 2d106det *alignment* model — whose eye/mouth
 * points were fixed to the orbit/contour and did NOT move with the eyelids or
 * jaw — Face Mesh fits a deformable mesh to the face surface, so its eyelid and
 * inner-lip landmarks genuinely track soft-tissue motion. That makes the classic
 * geometric metrics below (EAR, MAR, mouth-corner span) reliable expression
 * signals.
 *
 * Canonical MediaPipe Face Mesh indices used here (0-indexed):
 *   Right eye:  outer 33,  inner 133,  upper lids 159/158, lower lids 145/153
 *   Left  eye:  outer 263, inner 362,  upper lids 386/387, lower lids 374/373
 *   Mouth:      corners 61/291, inner lips 13(up)/14(down), 81/178, 311/402
 *   Nose tip 1,  chin 152,  face-oval extremes 234 (right) / 454 (left)
 */

// Eye landmark indices (MediaPipe Face Mesh canonical).
const R_EYE_OUTER = 33;
const R_EYE_INNER = 133;
const R_EYE_UPPER = [159, 158] as const;
const R_EYE_LOWER = [145, 153] as const;
const L_EYE_OUTER = 263;
const L_EYE_INNER = 362;
const L_EYE_UPPER = [386, 387] as const;
const L_EYE_LOWER = [374, 373] as const;

// Eye ring points used to compute a stable eye centre (for IOD / alignment).
const RIGHT_EYE = [33, 133, 159, 145, 158, 153, 160, 144] as const;
const LEFT_EYE = [263, 362, 386, 374, 387, 373, 385, 380] as const;

// Mouth landmark indices.
const MOUTH_CORNER_R = 61;
const MOUTH_CORNER_L = 291;
const MOUTH_INNER_UP = 13;
const MOUTH_INNER_LO = 14;
const MOUTH_INNER_PAIRS = [
  [13, 14],
  [81, 178],
  [311, 402],
] as const;

const NOSE_TIP = 1;
const CHIN = 152;
const FACE_LEFT = 234; // image-right / subject-left-most oval point
const FACE_RIGHT = 454;

function get(landmarks: Landmark[], index: number): Landmark {
  const l = landmarks[index];
  if (!l) {
    throw new Error(`gestureAnalyzer: landmark index ${index} out of range`);
  }
  return l;
}

function dist(a: Landmark, b: Landmark): number {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  return Math.sqrt(dx * dx + dy * dy);
}

function centroid(landmarks: Landmark[], indices: readonly number[]): Landmark {
  let sx = 0;
  let sy = 0;
  for (const i of indices) {
    const p = get(landmarks, i);
    sx += p.x;
    sy += p.y;
  }
  const n = indices.length || 1;
  return { x: sx / n, y: sy / n };
}

/**
 * Eye Aspect Ratio for a single eye (dlib-style 6-point analog):
 *   EAR = (‖upper₁−lower₁‖ + ‖upper₂−lower₂‖) / (2·‖outer−inner‖)
 *
 * On Face Mesh: open eye ≈ 0.28–0.42, closed eye ≈ 0.05–0.15.
 */
function eyeAspectRatio(
  landmarks: Landmark[],
  outer: number,
  inner: number,
  upper: readonly [number, number],
  lower: readonly [number, number],
): number {
  const v1 = dist(get(landmarks, upper[0]), get(landmarks, lower[0]));
  const v2 = dist(get(landmarks, upper[1]), get(landmarks, lower[1]));
  const h = dist(get(landmarks, outer), get(landmarks, inner));
  if (h === 0) return 0;
  return (v1 + v2) / (2 * h);
}

export function calculateEAR(landmarks: Landmark[], eyeIndices: number[]): number {
  // Generic fallback (used externally); for blink detection use calculateAverageEAR.
  if (eyeIndices.length >= 6) {
    // Assume [outer, inner, up1, lo1, up2, lo2] ordering.
    const [outer, inner, up1, lo1, up2, lo2] = eyeIndices as number[];
    return eyeAspectRatio(
      landmarks,
      outer as number,
      inner as number,
      [up1 as number, up2 as number],
      [lo1 as number, lo2 as number],
    );
  }
  return calculateAverageEAR(landmarks);
}

/** Average Eye Aspect Ratio across both eyes — the value used for blink detection. */
export function calculateAverageEAR(landmarks: Landmark[]): number {
  const r = eyeAspectRatio(landmarks, R_EYE_OUTER, R_EYE_INNER, R_EYE_UPPER, R_EYE_LOWER);
  const l = eyeAspectRatio(landmarks, L_EYE_OUTER, L_EYE_INNER, L_EYE_UPPER, L_EYE_LOWER);
  return (r + l) / 2;
}

/** Distance between the two eye centres (scale-invariant denominator). */
export function calculateInterocularDistance(landmarks: Landmark[]): number {
  return dist(centroid(landmarks, RIGHT_EYE), centroid(landmarks, LEFT_EYE));
}

/**
 * Eye openness = average upper↔lower eyelid distance ÷ interocular distance.
 *
 * This is preferred over the classic EAR (which divides by the eye *width*,
 * i.e. corner-to-corner 33↔133) for blink detection on the base Face Mesh:
 * when the eye closes, the corners pull slightly inward so the eye width
 * shrinks too, which can make EAR *rise* on closure. IOD is a stable reference
 * unaffected by lid state, so a closing eye always lowers this metric.
 *
 * Open ≈ 0.06–0.10, closing reduces it toward ~0. Detection is relative
 * (fraction of the per-session open maximum), so absolute scale doesn't matter.
 */
export function eyeOpenness(landmarks: Landmark[]): number {
  const iod = calculateInterocularDistance(landmarks);
  if (iod === 0) return 0;
  const rV =
    (dist(get(landmarks, 159), get(landmarks, 145)) +
      dist(get(landmarks, 158), get(landmarks, 153))) /
    2;
  const lV =
    (dist(get(landmarks, 386), get(landmarks, 374)) +
      dist(get(landmarks, 387), get(landmarks, 373))) /
    2;
  return (rV + lV) / 2 / iod;
}

/** Horizontal distance between the mouth corners. */
export function calculateMouthWidth(landmarks: Landmark[]): number {
  return dist(get(landmarks, MOUTH_CORNER_R), get(landmarks, MOUTH_CORNER_L));
}

/**
 * Smile metric: mouth-corner span ÷ interocular distance. ~0.9–1.0 neutral,
 * rises when the corners pull apart in a smile.
 */
export function smileRatio(landmarks: Landmark[]): number {
  const io = calculateInterocularDistance(landmarks);
  return io === 0 ? 0 : calculateMouthWidth(landmarks) / io;
}

/**
 * Lip-corner elevation relative to the mouth centre, normalised by mouth width.
 *   > 0  → corners raised above the inner-lip centre = smile
 *   ≈ 0  → neutral
 * (Image y increases downward, so a smaller corner-y means raised corners.)
 */
export function lipCurvature(landmarks: Landmark[]): number {
  const cornerR = get(landmarks, MOUTH_CORNER_R);
  const cornerL = get(landmarks, MOUTH_CORNER_L);
  const width = dist(cornerR, cornerL);
  if (width === 0) return 0;
  const centerY =
    (get(landmarks, MOUTH_INNER_UP).y + get(landmarks, MOUTH_INNER_LO).y) / 2;
  const cornerAvgY = (cornerR.y + cornerL.y) / 2;
  return (centerY - cornerAvgY) / width;
}

/**
 * Mouth Aspect Ratio: average inner-lip vertical opening ÷ mouth width.
 * Closed ≈ 0.0–0.08, wide-open ≈ 0.5–0.8 — a direct, reliable open-mouth signal.
 */
export function calculateMAR(landmarks: Landmark[]): number {
  const width = calculateMouthWidth(landmarks);
  if (width === 0) return 0;
  let vSum = 0;
  for (const [up, lo] of MOUTH_INNER_PAIRS) {
    vSum += dist(get(landmarks, up), get(landmarks, lo));
  }
  return vSum / MOUTH_INNER_PAIRS.length / width;
}

/**
 * Mouth aperture: inner-lip vertical gap ÷ mouth width. Kept for debug parity;
 * detection uses calculateMAR / innerLipOpening.
 */
export function mouthAperture(landmarks: Landmark[]): number {
  return calculateMAR(landmarks);
}

/**
 * Inner-lip opening: the central inner-lip vertical gap (13↔14), normalised by
 * interocular distance (a stable reference unaffected by jaw motion).
 * Closed ≈ 0.0–0.05, wide-open ≈ 0.4–0.7.
 */
export function innerLipOpening(landmarks: Landmark[]): number {
  const iod = calculateInterocularDistance(landmarks);
  if (iod === 0) return 0;
  return dist(get(landmarks, MOUTH_INNER_UP), get(landmarks, MOUTH_INNER_LO)) / iod;
}

/**
 * Jaw-drop: vertical gap between chin tip (152) and nose tip (1), normalised by
 * IOD. On the deformable Face Mesh the chin point follows the jaw, so this rises
 * when the mouth opens — a useful secondary open-mouth signal.
 */
export function jawDrop(landmarks: Landmark[]): number {
  const chin = get(landmarks, CHIN);
  const nose = get(landmarks, NOSE_TIP);
  const iod = calculateInterocularDistance(landmarks);
  if (iod === 0) return 0;
  return Math.max(0, (chin.y - nose.y) / iod);
}

function faceWidthOf(landmarks: Landmark[]): number {
  return Math.abs(get(landmarks, FACE_LEFT).x - get(landmarks, FACE_RIGHT).x);
}

/**
 * Head-pose estimate from eye centres + nose/chin.
 *   yaw = (nose.x − eyeMidX) / horizontalIOD   (≈0 frontal, sign follows turn)
 *   pitch derived from nose-vs-eye vertical offset
 *   roll from the eye-centre line angle
 *
 * GestureVerification uses per-gesture deltas rather than absolute thresholds,
 * so small calibration biases cancel out.
 */
export function estimateHeadPose(landmarks: Landmark[]): HeadPose {
  const nose = get(landmarks, NOSE_TIP);
  const chin = get(landmarks, CHIN);
  const r = centroid(landmarks, RIGHT_EYE);
  const l = centroid(landmarks, LEFT_EYE);

  const eyeMidX = (l.x + r.x) / 2;
  const eyeMidY = (l.y + r.y) / 2;
  const eyeMid: Landmark = { x: eyeMidX, y: eyeMidY };

  const horizontalIOD = Math.max(Math.abs(l.x - r.x), 1);
  const yaw = (nose.x - eyeMidX) / horizontalIOD;

  const faceHeight = dist(eyeMid, chin);
  const pitchRatio = faceHeight === 0 ? 0 : (nose.y - eyeMidY) / faceHeight - 0.5;
  const pitch = -pitchRatio * 120;

  const roll = (Math.atan2(l.y - r.y, l.x - r.x) * 180) / Math.PI;

  return { pitch, yaw, roll };
}

// Exported so the UI can draw threshold markers on progress bars.
export const GESTURE_THRESHOLDS = {
  // EAR below this = eyes closed. Face Mesh open-eye EAR ≈ 0.30, closed ≈ 0.10.
  EAR_BLINK: 0.18,
  // Eye-based yaw: ratio of nose offset to horizontal IOD (not degrees).
  YAW_TURN: 0.15,
  // mouth-corner span / IOD. Neutral ≈ 0.95, broad smile ≈ 1.12+.
  SMILE_RATIO: 1.08,
  // MAR above this = mouth open. Closed ≈ 0.05, wide-open ≈ 0.6.
  MAR_OPEN: 0.35,
} as const;

export function detectGesture(
  gesture: GestureType,
  landmarks: Landmark[],
  _faceWidth: number,
  _faceHeight: number,
): boolean {
  switch (gesture) {
    case GestureType.SMILE:
      return smileRatio(landmarks) > GESTURE_THRESHOLDS.SMILE_RATIO;

    case GestureType.OPEN_MOUTH:
      return calculateMAR(landmarks) > GESTURE_THRESHOLDS.MAR_OPEN;

    case GestureType.BLINK:
      return calculateAverageEAR(landmarks) < GESTURE_THRESHOLDS.EAR_BLINK;

    case GestureType.TURN_LEFT:
      return estimateHeadPose(landmarks).yaw > GESTURE_THRESHOLDS.YAW_TURN;

    case GestureType.TURN_RIGHT:
      return estimateHeadPose(landmarks).yaw < -GESTURE_THRESHOLDS.YAW_TURN;

    case GestureType.NOD:
    case GestureType.RAISE_HAND:
    case GestureType.THUMBS_UP:
    case GestureType.PEACE_SIGN:
      return false;

    default:
      return false;
  }
}

/**
 * Stateful tracker for temporal gestures (BLINK, NOD). Feed one sample per
 * frame; `update` returns true on the frame the gesture completes. Construct
 * one tracker per gesture attempt.
 */
export class TemporalGestureTracker {
  private blinkDone = false;
  private nodPhase = 0; // 0:start 1:down 2:up 3:back-down -> done

  constructor(private readonly gesture: GestureType, _holdFrames: number) {}

  update(landmarks: Landmark[]): boolean {
    if (this.gesture === GestureType.BLINK) {
      return this.updateBlink(landmarks);
    }
    if (this.gesture === GestureType.NOD) {
      return this.updateNod(landmarks);
    }
    return false;
  }

  private updateBlink(landmarks: Landmark[]): boolean {
    if (this.blinkDone) {
      return true;
    }
    if (calculateAverageEAR(landmarks) < GESTURE_THRESHOLDS.EAR_BLINK) {
      this.blinkDone = true;
      return true;
    }
    return false;
  }

  private updateNod(landmarks: Landmark[]): boolean {
    const { pitch } = estimateHeadPose(landmarks);
    switch (this.nodPhase) {
      case 0:
        if (pitch < -12) this.nodPhase = 1;
        break;
      case 1:
        if (pitch > 12) this.nodPhase = 2;
        break;
      case 2:
        if (pitch < -12) this.nodPhase = 3;
        break;
      default:
        break;
    }
    return this.nodPhase >= 3;
  }
}

export const EYE_INDICES = { LEFT_EYE, RIGHT_EYE };
export const LANDMARK_REGIONS = {
  RIGHT_EYE,
  LEFT_EYE,
  MOUTH_CORNER_R,
  MOUTH_CORNER_L,
  NOSE_TIP,
  CHIN,
};
export { faceWidthOf };
