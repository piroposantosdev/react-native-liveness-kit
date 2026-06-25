import { useCallback, useMemo } from 'react';

import {
  AGE_BUCKET_MIDPOINTS,
  AGE_GENDER_MODULE,
  AgeGenderModel,
} from '../models/AgeGenderModel';
import { FACE_DETECTOR_MODULE, FaceDetectorModel } from '../models/FaceDetectorModel';
import {
  FACE_LANDMARKS_MODULE,
  FaceLandmarksModel,
} from '../models/FaceLandmarksModel';
import { GENDER_MODULE, GenderModel } from '../models/GenderModel';
import type { AgeEstimationResult, AgeGroup, BoundingBox, Landmark } from '../types';
import { alignedCropBox } from '../utils/faceAlign';
import { cropAndResize, getImageSize } from '../utils/imagePreprocessor';
import { useModelSession } from './useModelSession';

const AGE_MIDPOINTS = AGE_BUCKET_MIDPOINTS;

// FairFace ViT input size
const AGE_INPUT_SIZE = 224;
// InsightFace genderage input size
const GENDER_INPUT_SIZE = 96;

function confidenceIntervalFromProbs(
  probs: Float32Array,
  estimatedAge: number,
): { min: number; max: number } {
  if (probs.length === 0) {
    return {
      min: Math.max(0, Math.round(estimatedAge - 5)),
      max: Math.round(estimatedAge + 5),
    };
  }
  let variance = 0;
  for (let i = 0; i < probs.length && i < AGE_MIDPOINTS.length; i += 1) {
    const m = AGE_MIDPOINTS[i] as number;
    variance += (probs[i] as number) * (m - estimatedAge) * (m - estimatedAge);
  }
  // Use ~half std-dev for a tighter window
  const window = Math.min(7, Math.max(3, Math.sqrt(variance) * 0.5));
  return {
    min: Math.max(0, Math.round(estimatedAge - window)),
    max: Math.round(estimatedAge + window),
  };
}

export interface UseAgeEstimationOptions {
  confidenceThreshold?: number;
  maxFaces?: number;
}

export interface UseAgeEstimationResult {
  isLoading: boolean;
  error: Error | null;
  analyze: (
    imageUri: string,
    sourceWidth: number,
    sourceHeight: number,
    options?: UseAgeEstimationOptions,
  ) => Promise<AgeEstimationResult[]>;
}

export function useAgeEstimation(): UseAgeEstimationResult {
  const detector = useModelSession(FACE_DETECTOR_MODULE);
  const ageGender = useModelSession(AGE_GENDER_MODULE);
  const genderM = useModelSession(GENDER_MODULE);
  const landmarksM = useModelSession(FACE_LANDMARKS_MODULE);

  const isLoading =
    detector.isLoading || ageGender.isLoading || genderM.isLoading || landmarksM.isLoading;
  const error = detector.error ?? ageGender.error ?? genderM.error ?? landmarksM.error;

  const analyze = useCallback<UseAgeEstimationResult['analyze']>(
    async (imageUri, _callerW, _callerH, options) => {
      if (!detector.session || !ageGender.session || !genderM.session || !landmarksM.session) {
        throw new Error('Models are not loaded yet');
      }
      const confidenceThreshold = options?.confidenceThreshold ?? 0.25;
      const maxFaces = options?.maxFaces ?? 5;

      const detectorModel = new FaceDetectorModel(detector.session);
      const ageModel = new AgeGenderModel(ageGender.session);
      const genderModel = new GenderModel(genderM.session);
      const landmarksModel = new FaceLandmarksModel(landmarksM.session);

      // Always derive the real (EXIF-corrected) dimensions from the image itself.
      // takePhoto() often reports raw landscape dimensions for a portrait photo,
      // and feeding those to the detector maps every box into the wrong coordinate
      // space — the box (and the crop fed to the models) lands off the face.
      const { width: sourceWidth, height: sourceHeight } = await getImageSize(imageUri);

      const faces = await detectorModel.detect(imageUri, sourceWidth, sourceHeight, {
        scoreThreshold: 0.2,
        maxFaces,
      });

      const results: AgeEstimationResult[] = [];
      for (let i = 0; i < faces.length; i += 1) {
        const face = faces[i];
        if (!face) {
          continue;
        }

        // Build a square crop centered on the face bbox (1.3× the larger dimension).
        const bb = face.boundingBox;
        const cx = bb.x + bb.width / 2;
        const cy = bb.y + bb.height / 2;
        const side = Math.max(bb.width, bb.height) * 1.3;
        const box = {
          x: cx - side / 2,
          y: cy - side / 2,
          width: side,
          height: side,
        };

        // FairFace ViT requires 224×224 — feeding 96×96 produces wrong age.
        // FairFace is robust to the loose 1.3× crop, so it keeps using it.
        const ageCropUri = await cropAndResize(imageUri, box, {
          width: AGE_INPUT_SIZE,
          height: AGE_INPUT_SIZE,
        });

        // InsightFace genderage is trained on an EYE-ALIGNED crop (norm_crop),
        // not a loose bbox — feeding a loose/rotated crop flips borderline cases
        // (e.g. a bearded man read as female). Run Face Mesh to get an aligned
        // crop, exactly like the ArcFace path, then resize that to 96×96.
        let genderBox: BoundingBox = box;
        try {
          const lmMargin: BoundingBox = {
            x: cx - (Math.max(bb.width, bb.height) * 1.5) / 2,
            y: cy - (Math.max(bb.width, bb.height) * 1.5) / 2,
            width: Math.max(bb.width, bb.height) * 1.5,
            height: Math.max(bb.width, bb.height) * 1.5,
          };
          const lmCropUri = await cropAndResize(imageUri, lmMargin, { width: 256, height: 256 });
          const lm = await landmarksModel.detect(lmCropUri);
          const lmScale = lmMargin.width / lm.cropSize;
          const mapped: Landmark[] = lm.landmarks.map((l) => ({
            x: lmMargin.x + l.x * lmScale,
            y: lmMargin.y + l.y * lmScale,
          }));
          genderBox = alignedCropBox(mapped, face.boundingBox);
        } catch {
          // Landmark step failed — fall back to the loose bbox crop.
          genderBox = box;
        }
        const genderCropUri = await cropAndResize(imageUri, genderBox, {
          width: GENDER_INPUT_SIZE,
          height: GENDER_INPUT_SIZE,
        });

        const [raw, gResult] = await Promise.all([
          ageModel.estimate(ageCropUri),
          genderModel.predict(genderCropUri),
        ]);

        if (raw.confidence < confidenceThreshold) {
          continue;
        }

        results.push({
          estimatedAge: Math.round(raw.estimatedAge),
          ageGroup: raw.ageGroup as AgeGroup,
          confidence: raw.confidence,
          confidenceInterval: confidenceIntervalFromProbs(
            raw.ageProbabilities,
            raw.estimatedAge,
          ),
          gender: gResult.gender,
          genderConfidence: gResult.confidence,
          faceIndex: i,
          boundingBox: face.boundingBox,
        });
      }

      return results;
    },
    [detector.session, ageGender.session, genderM.session],
  );

  return useMemo(
    () => ({ isLoading, error, analyze }),
    [isLoading, error, analyze],
  );
}
