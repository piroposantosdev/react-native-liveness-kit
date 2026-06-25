import type { BoundingBox, Landmark } from '../types';

/**
 * Computes a scale-and-position-aligned square crop in original-image space,
 * anchored on the eyes so the face lands at the InsightFace canonical position.
 *
 * InsightFace canonical positions (112×112 template):
 *   right eye (image-left, subject's right): (38.29, 51.70)
 *   left  eye (image-right, subject's left): (73.53, 51.50)
 *   IOD_canonical = 35.24 px  |  eye-midpoint = (55.91, 51.60)
 *   crop-center is 4.4 canonical px below the eye-midpoint.
 *
 * The returned box is independent of the final resize target: cropping it and
 * resizing to 112 feeds ArcFace; resizing the same box to 96 feeds the
 * InsightFace genderage model — both expect this same aligned framing, which is
 * far more accurate than a loose bounding-box crop.
 *
 * Uses MediaPipe Face Mesh eye landmarks. Falls back to `bbox` when landmarks
 * are missing/degenerate.
 */
export function alignedCropBox(landmarks: Landmark[], bbox: BoundingBox): BoundingBox {
  if (landmarks.length < 468) return bbox;

  // Eye centres ≈ midpoint of each eye's outer/inner corner.
  // Right eye (subject's right = image left): outer 33, inner 133.
  const rCx = (landmarks[33]!.x + landmarks[133]!.x) / 2;
  const rCy = (landmarks[33]!.y + landmarks[133]!.y) / 2;
  // Left eye (subject's left = image right): outer 263, inner 362.
  const lCx = (landmarks[263]!.x + landmarks[362]!.x) / 2;
  const lCy = (landmarks[263]!.y + landmarks[362]!.y) / 2;

  const iod = Math.hypot(lCx - rCx, lCy - rCy);
  if (iod < 10) return bbox;

  // 1 canonical pixel ≈ iod / 35.24 image pixels.
  const scale = iod / 35.24;
  // Cap to a 1.5× bbox margin so a close-up selfie's large IOD can't blow the
  // crop far outside the image.
  const maxSize = Math.max(bbox.width, bbox.height) * 1.5;
  const size = Math.min(Math.round(112 * scale), Math.round(maxSize));

  // Crop centre = eye midpoint shifted 4.4 canonical px down.
  const cx = (rCx + lCx) / 2;
  const cy = (rCy + lCy) / 2 + 4.4 * scale;

  // Clamp to non-negative offsets: ImageEditor.cropImage with negative x/y
  // returns undefined results (blank image on iOS, crash on Android).
  const x = Math.max(0, Math.round(cx - size / 2));
  const y = Math.max(0, Math.round(cy - size / 2));

  return { x, y, width: size, height: size };
}
