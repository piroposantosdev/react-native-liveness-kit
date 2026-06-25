import { useCallback, useMemo } from 'react';

import {
  FACE_DETECTOR_INPUT_SIZE,
  FACE_DETECTOR_MODULE,
  FaceDetectorModel,
} from '../models/FaceDetectorModel';
import {
  LIVENESS_INPUT_SIZE,
  LIVENESS_MODULE_1,
  LIVENESS_MODULE_2,
  LivenessModel,
} from '../models/LivenessModel';
import type { BoundingBox } from '../types';
import { cropAndResize } from '../utils/imagePreprocessor';
import { cropResizeHWC, hwcToNCHW } from '../utils/tensorUtils';
import { useModelSession } from './useModelSession';

export interface FrameLivenessResult {
  faceDetected: boolean;
  boundingBox: BoundingBox | null;
  /** Weighted "real" score in [0,1]; null when no face was detected. */
  score: number | null;
}

export interface UseLivenessResult {
  isLoading: boolean;
  error: Error | null;
  /**
   * Runs detection + dual-FASNet liveness on a single captured frame file.
   */
  analyzeFrame: (
    frameUri: string,
    sourceWidth: number,
    sourceHeight: number,
  ) => Promise<FrameLivenessResult>;
  /**
   * Real-time path: runs detection + liveness directly on an interleaved HWC
   * RGB uint8 buffer (from vision-camera-resize-plugin) of `size`×`size`. No
   * files, no image-editor — much faster, used by the frame processor.
   * `size` must equal the detector input (640).
   */
  analyzeFrameTensor: (rgb: Uint8Array, size: number) => Promise<FrameLivenessResult>;
}

/**
 * Loads the face detector and both FASNet liveness models, exposing a
 * per-frame analyzer. Frame accumulation / thresholding lives in the component
 * so it can drive the UI directly.
 */
export function useLiveness(): UseLivenessResult {
  const detector = useModelSession(FACE_DETECTOR_MODULE);
  const liveness1 = useModelSession(LIVENESS_MODULE_1);
  const liveness2 = useModelSession(LIVENESS_MODULE_2);

  const isLoading = detector.isLoading || liveness1.isLoading || liveness2.isLoading;
  const error = detector.error ?? liveness1.error ?? liveness2.error;

  const analyzeFrame = useCallback<UseLivenessResult['analyzeFrame']>(
    async (frameUri, sourceWidth, sourceHeight) => {
      if (!detector.session || !liveness1.session || !liveness2.session) {
        throw new Error('Models are not loaded yet');
      }

      const detectorModel = new FaceDetectorModel(detector.session);
      const livenessModel = new LivenessModel(liveness1.session, liveness2.session);

      const faces = await detectorModel.detect(frameUri, sourceWidth, sourceHeight, {
        scoreThreshold: 0.3,
        maxFaces: 1,
      });

      const face = faces[0];
      if (!face) {
        return { faceDetected: false, boundingBox: null, score: null };
      }

      // MiniFASNetV2 (model 1, scale 2.7) and MiniFASNetV1SE (model 2, scale 4.0)
      // were trained with a centered crop of 2.7× and 4.0× the face bounding box.
      // cropAndResize clamps to image boundaries, so over-shooting is safe.
      const tight = face.boundingBox;
      const makeCrop = (box: BoundingBox, scale: number): BoundingBox => {
        const cx = box.x + box.width / 2;
        const cy = box.y + box.height / 2;
        const nw = box.width * scale;
        const nh = box.height * scale;
        return { x: cx - nw / 2, y: cy - nh / 2, width: nw, height: nh };
      };
      const wide = makeCrop(tight, 4.0);

      const [scale1Uri, scale2Uri] = await Promise.all([
        cropAndResize(frameUri, makeCrop(tight, 2.7), { width: 80, height: 80 }),
        cropAndResize(frameUri, wide, { width: 80, height: 80 }),
      ]);

      const raw = await livenessModel.predict(scale1Uri, scale2Uri);

      return {
        faceDetected: true,
        boundingBox: tight,
        score: raw.score,
      };
    },
    [detector.session, liveness1.session, liveness2.session],
  );

  const analyzeFrameTensor = useCallback<UseLivenessResult['analyzeFrameTensor']>(
    async (rgb, size) => {
      if (!detector.session || !liveness1.session || !liveness2.session) {
        throw new Error('Models are not loaded yet');
      }
      const detectorModel = new FaceDetectorModel(detector.session);
      const livenessModel = new LivenessModel(liveness1.session, liveness2.session);

      // Detector input is fixed at 640; the frame is already resized to it.
      const detInput = hwcToNCHW(rgb, FACE_DETECTOR_INPUT_SIZE);
      const faces = await detectorModel.detectFromTensorData(
        detInput,
        size,
        size,
        0.3,
        0.45,
        1,
      );
      const face = faces[0];
      if (!face) {
        return { faceDetected: false, boundingBox: null, score: null };
      }

      const tight = face.boundingBox;
      const margin = 0.2;
      const wide: BoundingBox = {
        x: tight.x - tight.width * margin,
        y: tight.y - tight.height * margin,
        width: tight.width * (1 + 2 * margin),
        height: tight.height * (1 + 2 * margin),
      };

      const crop1 = cropResizeHWC(rgb, size, size, tight, LIVENESS_INPUT_SIZE);
      const crop2 = cropResizeHWC(rgb, size, size, wide, LIVENESS_INPUT_SIZE);
      const raw = await livenessModel.predictFromTensorData(
        hwcToNCHW(crop1, LIVENESS_INPUT_SIZE),
        hwcToNCHW(crop2, LIVENESS_INPUT_SIZE),
      );

      return { faceDetected: true, boundingBox: tight, score: raw.score };
    },
    [detector.session, liveness1.session, liveness2.session],
  );

  return useMemo(
    () => ({ isLoading, error, analyzeFrame, analyzeFrameTensor }),
    [isLoading, error, analyzeFrame, analyzeFrameTensor],
  );
}
