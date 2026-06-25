import type { InferenceSession } from 'onnxruntime-react-native';

import type { BoundingBox, FaceDetection } from '../types';
import { imageUriToFloat32Array } from '../utils/imagePreprocessor';
import { makeNCHWTensor, toFloat32Array } from '../utils/tensorUtils';

/** Static asset reference — bundled, never downloaded at runtime. */
// eslint-disable-next-line @typescript-eslint/no-var-requires
export const FACE_DETECTOR_MODULE = require('../../models/face_detector.onnx') as number;

const INPUT_SIZE = 640;

export interface FaceDetectorOptions {
  /** Minimum confidence to keep a detection. */
  scoreThreshold?: number;
  /** IoU threshold for non-maximum suppression. */
  iouThreshold?: number;
  /** Hard cap on returned detections. */
  maxFaces?: number;
}

function iou(a: BoundingBox, b: BoundingBox): number {
  const ax2 = a.x + a.width;
  const ay2 = a.y + a.height;
  const bx2 = b.x + b.width;
  const by2 = b.y + b.height;

  const interX1 = Math.max(a.x, b.x);
  const interY1 = Math.max(a.y, b.y);
  const interX2 = Math.min(ax2, bx2);
  const interY2 = Math.min(ay2, by2);

  const interW = Math.max(0, interX2 - interX1);
  const interH = Math.max(0, interY2 - interY1);
  const inter = interW * interH;
  const union = a.width * a.height + b.width * b.height - inter;
  return union <= 0 ? 0 : inter / union;
}

function nonMaxSuppression(
  dets: FaceDetection[],
  iouThreshold: number,
  maxFaces: number,
): FaceDetection[] {
  const sorted = [...dets].sort((p, q) => q.confidence - p.confidence);
  const kept: FaceDetection[] = [];
  for (const det of sorted) {
    let overlaps = false;
    for (const k of kept) {
      if (iou(det.boundingBox, k.boundingBox) > iouThreshold) {
        overlaps = true;
        break;
      }
    }
    if (!overlaps) {
      kept.push(det);
      if (kept.length >= maxFaces) {
        break;
      }
    }
  }
  return kept;
}

/**
 * YOLOv8n-face detector. Expects a [1,3,640,640] float32 input normalized to
 * 0-1 and decodes the standard YOLOv8 output layout [1, C, 8400] where the
 * first 4 channels are box (cx,cy,w,h in input pixels) and channel 4 is the
 * face confidence (any further channels — landmarks — are ignored here).
 */
export class FaceDetectorModel {
  constructor(private readonly session: InferenceSession) {}

  /**
   * Detects faces in an image file. Returned bounding boxes are expressed in
   * the pixel coordinates of the **original** image (so they can be used
   * directly for cropping).
   */
  async detect(
    imageUri: string,
    sourceWidth: number,
    sourceHeight: number,
    options: FaceDetectorOptions = {},
  ): Promise<FaceDetection[]> {
    const scoreThreshold = options.scoreThreshold ?? 0.5;
    const iouThreshold = options.iouThreshold ?? 0.45;
    const maxFaces = options.maxFaces ?? 10;

    const input = await imageUriToFloat32Array(imageUri, INPUT_SIZE, INPUT_SIZE);
    return this.detectFromTensorData(
      input,
      sourceWidth,
      sourceHeight,
      scoreThreshold,
      iouThreshold,
      maxFaces,
    );
  }

  /**
   * Runs detection from a pre-built NCHW Float32Array (used by the live
   * frame-processor path, which already produced normalized pixels).
   */
  async detectFromTensorData(
    input: Float32Array,
    sourceWidth: number,
    sourceHeight: number,
    scoreThreshold: number,
    iouThreshold: number,
    maxFaces: number,
  ): Promise<FaceDetection[]> {
    const inputName = this.session.inputNames[0] as string;
    const outputName = this.session.outputNames[0] as string;
    const tensor = makeNCHWTensor(input, INPUT_SIZE, INPUT_SIZE);

    const feeds: Record<string, typeof tensor> = { [inputName]: tensor };
    const results = await this.session.run(feeds);
    const output = results[outputName];
    if (!output) {
      throw new Error('FaceDetectorModel: model produced no output tensor');
    }

    const data = toFloat32Array(output.data);
    const dims = output.dims;

    // Expect [1, channels, anchors]; transpose-agnostic read below.
    const channels = dims[1] as number;
    const anchors = dims[2] as number;

    const scaleX = sourceWidth / INPUT_SIZE;
    const scaleY = sourceHeight / INPUT_SIZE;

    const dets: FaceDetection[] = [];
    for (let i = 0; i < anchors; i += 1) {
      // Channel-major layout: value(channel, anchor) = data[channel*anchors + anchor]
      const cx = data[0 * anchors + i] as number;
      const cy = data[1 * anchors + i] as number;
      const w = data[2 * anchors + i] as number;
      const h = data[3 * anchors + i] as number;
      const score = data[4 * anchors + i] as number;

      if (channels < 5 || score < scoreThreshold) {
        continue;
      }

      const x = (cx - w / 2) * scaleX;
      const y = (cy - h / 2) * scaleY;
      dets.push({
        boundingBox: {
          x,
          y,
          width: w * scaleX,
          height: h * scaleY,
        },
        confidence: score,
      });
    }

    return nonMaxSuppression(dets, iouThreshold, maxFaces);
  }
}

export const FACE_DETECTOR_INPUT_SIZE = INPUT_SIZE;
