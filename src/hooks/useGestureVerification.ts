import { useCallback, useMemo, useRef } from 'react';

import { FACE_DETECTOR_MODULE, FaceDetectorModel } from '../models/FaceDetectorModel';
import {
  FACE_EMBEDDING_MODULE,
  FaceEmbeddingModel,
} from '../models/FaceEmbeddingModel';
import {
  FACE_LANDMARKS_MODULE,
  FaceLandmarksModel,
} from '../models/FaceLandmarksModel';
import type { BoundingBox, Landmark } from '../types';
import { cosineSimilarity } from '../utils/cosineSimilarity';
import { alignedCropBox } from '../utils/faceAlign';
import {
  base64ToImageFile,
  cropAndResize,
  getImageSize,
} from '../utils/imagePreprocessor';
import {
  cropResizeHWC,
  hwcToNCHW,
  hwcUint8ToFloat,
} from '../utils/tensorUtils';
import { useModelSession } from './useModelSession';

export interface FrameLandmarks {
  landmarks: Landmark[];
  faceBox: BoundingBox;
  faceWidth: number;
  faceHeight: number;
}

export interface UseGestureVerificationResult {
  isLoading: boolean;
  error: Error | null;
  /** Computes and caches the reference embedding from the enrollment photo. */
  setReferenceImage: (
    base64: string,
    width: number,
    height: number,
  ) => Promise<void>;
  hasReference: () => boolean;
  /** Detects the face + landmarks in a frame (null if no face). */
  analyzeLandmarks: (
    frameUri: string,
    sourceWidth: number,
    sourceHeight: number,
  ) => Promise<FrameLandmarks | null>;
  /** Embeds the face in a frame and returns cosine similarity to the reference. */
  matchIdentity: (
    frameUri: string,
    faceBox: BoundingBox,
    landmarks?: Landmark[],
  ) => Promise<number>;
  /**
   * Frame-processor path: detects face + landmarks directly from an interleaved
   * HWC RGB uint8 buffer (from vision-camera-resize-plugin) of `size`×`size`.
   * No file I/O — much faster than the URI-based path.
   */
  analyzeLandmarksFromTensor: (
    rgb: Uint8Array,
    size: number,
  ) => Promise<FrameLandmarks | null>;
  /**
   * Frame-processor path: crops the face region from the HWC buffer, runs
   * ArcFace, and returns cosine similarity to the stored reference embedding.
   */
  matchIdentityFromTensor: (
    rgb: Uint8Array,
    size: number,
    faceBox: BoundingBox,
  ) => Promise<number>;
}


/**
 * Loads the face-detector, landmark and ArcFace embedding models. Holds the
 * reference embedding in a ref so it persists across the gesture loop.
 */
export function useGestureVerification(): UseGestureVerificationResult {
  const detector = useModelSession(FACE_DETECTOR_MODULE);
  const landmarks = useModelSession(FACE_LANDMARKS_MODULE);
  const embedding = useModelSession(FACE_EMBEDDING_MODULE);

  const referenceEmbedding = useRef<Float32Array | null>(null);

  const isLoading = detector.isLoading || landmarks.isLoading || embedding.isLoading;
  const error = detector.error ?? landmarks.error ?? embedding.error;

  const setReferenceImage = useCallback<UseGestureVerificationResult['setReferenceImage']>(
    async (base64, width, height) => {
      if (!detector.session || !landmarks.session || !embedding.session) {
        throw new Error('Models are not loaded yet');
      }
      const uri = await base64ToImageFile(base64);

      let w = width;
      let h = height;
      if (!w || !h) {
        const size = await getImageSize(uri);
        w = size.width;
        h = size.height;
      }

      const detectorModel = new FaceDetectorModel(detector.session);
      const landmarksModel = new FaceLandmarksModel(landmarks.session);
      const embeddingModel = new FaceEmbeddingModel(embedding.session);

      // Each stage is wrapped so a failure names the exact step + underlying
      // error in the surfaced REFERENCE_FACE_NOT_FOUND message (easier to debug).
      const stage = async <T,>(name: string, fn: () => Promise<T>): Promise<T> => {
        try {
          return await fn();
        } catch (e) {
          const msg = e instanceof Error ? e.message : String(e);
          throw new Error(`[${name}] ${msg}`);
        }
      };

      const faces = await stage('detector', () =>
        detectorModel.detect(uri, w, h, { scoreThreshold: 0.3, maxFaces: 1 }),
      );
      const face = faces[0];
      if (!face) {
        throw new Error(`[detector] no face in reference (${w}x${h})`);
      }

      // Run landmark detection with 1.5× margin (same pipeline as analyzeLandmarks)
      // so we can compute an eye-aligned crop for ArcFace.
      const bb = face.boundingBox;
      const cx = bb.x + bb.width / 2;
      const cy = bb.y + bb.height / 2;
      const side = Math.max(bb.width, bb.height) * 1.5;
      const marginBox: BoundingBox = {
        x: cx - side / 2,
        y: cy - side / 2,
        width: side,
        height: side,
      };
      const lmCropUri = await stage('crop', () =>
        cropAndResize(uri, marginBox, { width: 256, height: 256 }),
      );
      const lmResult = await stage('landmark', () => landmarksModel.detect(lmCropUri));
      const lmScale = marginBox.width / lmResult.cropSize;
      const refLandmarks: Landmark[] = lmResult.landmarks.map((l) => ({
        x: marginBox.x + l.x * lmScale,
        y: marginBox.y + l.y * lmScale,
        ...(l.z !== undefined ? { z: l.z } : {}),
      }));

      const cropBox = alignedCropBox(refLandmarks, face.boundingBox);
      const cropUri = await stage('embed-crop', () =>
        cropAndResize(uri, cropBox, { width: 112, height: 112 }),
      );
      referenceEmbedding.current = await stage('embed', () => embeddingModel.embed(cropUri));
    },
    [detector.session, landmarks.session, embedding.session],
  );

  const hasReference = useCallback(() => referenceEmbedding.current !== null, []);

  const analyzeLandmarks = useCallback<UseGestureVerificationResult['analyzeLandmarks']>(
    async (frameUri, _callerW, _callerH) => {
      if (!detector.session || !landmarks.session) {
        throw new Error('Models are not loaded yet');
      }
      const detectorModel = new FaceDetectorModel(detector.session);
      const landmarksModel = new FaceLandmarksModel(landmarks.session);

      // Always derive dimensions from the image itself so EXIF-corrected portrait
      // sizes are used even when takePhoto() returns raw stored (landscape) dimensions.
      const { width: sourceWidth, height: sourceHeight } = await getImageSize(frameUri);

      const faces = await detectorModel.detect(frameUri, sourceWidth, sourceHeight, {
        scoreThreshold: 0.3,
        maxFaces: 1,
      });
      const face = faces[0];
      if (!face) {
        return null;
      }

      // MediaPipe Face Mesh expects a centered square crop with ~1.5× margin
      // around the tight bbox. Feeding a tight crop zooms the face too much and
      // produces inaccurate landmarks (wrong eyelid and contour positions).
      const bb = face.boundingBox;
      const cx = bb.x + bb.width / 2;
      const cy = bb.y + bb.height / 2;
      const side = Math.max(bb.width, bb.height) * 1.5;
      const marginBox: BoundingBox = {
        x: cx - side / 2,
        y: cy - side / 2,
        width: side,
        height: side,
      };

      const cropUri = await cropAndResize(frameUri, marginBox, {
        width: 256,
        height: 256,
      });
      const result = await landmarksModel.detect(cropUri);

      // marginBox is square, so scaleX === scaleY === side / cropSize (256).
      const scale = marginBox.width / result.cropSize;
      const mapped: Landmark[] = result.landmarks.map((l) => ({
        x: marginBox.x + l.x * scale,
        y: marginBox.y + l.y * scale,
        ...(l.z !== undefined ? { z: l.z } : {}),
      }));

      return {
        landmarks: mapped,
        faceBox: face.boundingBox,
        faceWidth: face.boundingBox.width,
        faceHeight: face.boundingBox.height,
      };
    },
    [detector.session, landmarks.session],
  );

  const matchIdentity = useCallback(
    async (frameUri: string, faceBox: BoundingBox, lms?: Landmark[]) => {
      if (!embedding.session) {
        throw new Error('Embedding model is not loaded yet');
      }
      if (!referenceEmbedding.current) {
        throw new Error('Reference embedding has not been set');
      }
      const embeddingModel = new FaceEmbeddingModel(embedding.session);
      const cropBox = lms ? alignedCropBox(lms, faceBox) : faceBox;
      const cropUri = await cropAndResize(frameUri, cropBox, { width: 112, height: 112 });
      const current = await embeddingModel.embed(cropUri);
      return cosineSimilarity(referenceEmbedding.current, current);
    },
    [embedding.session],
  );

  const analyzeLandmarksFromTensor = useCallback<UseGestureVerificationResult['analyzeLandmarksFromTensor']>(
    async (rgb, size) => {
      if (!detector.session || !landmarks.session) {
        throw new Error('Models are not loaded yet');
      }
      const detectorModel = new FaceDetectorModel(detector.session);
      const landmarksModel = new FaceLandmarksModel(landmarks.session);

      const detInput = hwcToNCHW(rgb, size);
      const faces = await detectorModel.detectFromTensorData(
        detInput, size, size, 0.3, 0.45, 1,
      );
      const face = faces[0];
      if (!face) {
        return null;
      }

      // Face Mesh "with attention" takes a 256×256 NHWC (channels-last) crop, 0-1.
      const crop256 = cropResizeHWC(rgb, size, size, face.boundingBox, 256);
      const result = await landmarksModel.detectFromTensorData(hwcUint8ToFloat(crop256, 256));

      const scaleX = face.boundingBox.width / result.cropSize;
      const scaleY = face.boundingBox.height / result.cropSize;
      const mapped: Landmark[] = result.landmarks.map((l) => ({
        x: face.boundingBox.x + l.x * scaleX,
        y: face.boundingBox.y + l.y * scaleY,
        ...(l.z !== undefined ? { z: l.z } : {}),
      }));

      return {
        landmarks: mapped,
        faceBox: face.boundingBox,
        faceWidth: face.boundingBox.width,
        faceHeight: face.boundingBox.height,
      };
    },
    [detector.session, landmarks.session],
  );

  const matchIdentityFromTensor = useCallback<UseGestureVerificationResult['matchIdentityFromTensor']>(
    async (rgb, size, faceBox) => {
      if (!embedding.session) {
        throw new Error('Embedding model is not loaded yet');
      }
      if (!referenceEmbedding.current) {
        throw new Error('Reference embedding has not been set');
      }
      const embeddingModel = new FaceEmbeddingModel(embedding.session);
      const crop112 = cropResizeHWC(rgb, size, size, faceBox, 112);
      const input = hwcToNCHW(crop112, 112, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]);
      const current = await embeddingModel.embedFromTensorData(input);
      return cosineSimilarity(referenceEmbedding.current, current);
    },
    [embedding.session],
  );

  return useMemo(
    () => ({
      isLoading,
      error,
      setReferenceImage,
      hasReference,
      analyzeLandmarks,
      matchIdentity,
      analyzeLandmarksFromTensor,
      matchIdentityFromTensor,
    }),
    [
      isLoading,
      error,
      setReferenceImage,
      hasReference,
      analyzeLandmarks,
      matchIdentity,
      analyzeLandmarksFromTensor,
      matchIdentityFromTensor,
    ],
  );
}
