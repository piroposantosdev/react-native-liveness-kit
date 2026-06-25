import type { InferenceSession } from 'onnxruntime-react-native';

import type { AgeGenderRawResult, AgeGroup, RGBTriplet } from '../types';
import { imageUriToFloat32Array } from '../utils/imagePreprocessor';
import { makeNCHWTensor, softmax, toFloat32Array } from '../utils/tensorUtils';

// eslint-disable-next-line @typescript-eslint/no-var-requires
export const AGE_GENDER_MODULE = require('../../models/age.onnx') as number;

const INPUT_SIZE = 224;

// FairFace ViT uses ViT-style normalization to [-1,1].
const MEAN: RGBTriplet = [0.5, 0.5, 0.5];
const STD: RGBTriplet = [0.5, 0.5, 0.5];

// 9 FairFace age buckets and their representative midpoints (years).
const AGE_BUCKET_MIDPOINTS = [1, 6, 15, 25, 35, 45, 55, 65, 75];

function ageGroupFromAge(age: number): AgeGroup {
  if (age < 13) return 'child';
  if (age < 19) return 'teen';
  if (age < 36) return 'young_adult';
  if (age < 56) return 'adult';
  return 'senior';
}

/**
 * **FairFace** age classifier (ViT, int8-quantized ≈ 83 MB,
 * onnx-community/fairface_age_image_detection-ONNX).
 * Input  [1,3,224,224] float32, RGB normalized to [-1,1].
 * Output [1,9] logits over age buckets
 * (0-2, 3-9, 10-19, 20-29, 30-39, 40-49, 50-59, 60-69, 70+).
 *
 * Bucket classification is far more stable across crops/angles than the small
 * regression models — the expected age is the softmax-weighted bucket midpoint.
 * FairFace does not predict gender; `genderProbabilities` is a placeholder.
 */
export class AgeGenderModel {
  constructor(private readonly session: InferenceSession) {}

  async estimate(faceImageUri: string): Promise<AgeGenderRawResult> {
    const input = await imageUriToFloat32Array(
      faceImageUri,
      INPUT_SIZE,
      INPUT_SIZE,
      MEAN,
      STD,
    );
    return this.estimateFromTensorData(input);
  }

  async estimateFromTensorData(input: Float32Array): Promise<AgeGenderRawResult> {
    const inputName = this.session.inputNames[0] as string;
    const outputName = this.session.outputNames[0] as string;
    const tensor = makeNCHWTensor(input, INPUT_SIZE, INPUT_SIZE);
    const results = await this.session.run({ [inputName]: tensor });
    const output = results[outputName];
    if (!output) {
      throw new Error('AgeGenderModel: model produced no output');
    }

    const probs = softmax(toFloat32Array(output.data));

    let estimatedAge = 0;
    let confidence = 0;
    for (let i = 0; i < probs.length && i < AGE_BUCKET_MIDPOINTS.length; i += 1) {
      const p = probs[i] as number;
      estimatedAge += p * (AGE_BUCKET_MIDPOINTS[i] as number);
      if (p > confidence) {
        confidence = p;
      }
    }

    return {
      ageProbabilities: probs,
      genderProbabilities: new Float32Array([0.5, 0.5]),
      estimatedAge,
      ageGroup: ageGroupFromAge(estimatedAge),
      confidence,
    };
  }
}

export const AGE_GENDER_INPUT_SIZE = INPUT_SIZE;
export { ageGroupFromAge, AGE_BUCKET_MIDPOINTS };
