import type { InferenceSession } from 'onnxruntime-react-native';

import type { RGBTriplet } from '../types';
import { imageUriToFloat32Array } from '../utils/imagePreprocessor';
import { makeNCHWTensor, softmax, toFloat32Array } from '../utils/tensorUtils';

// eslint-disable-next-line @typescript-eslint/no-var-requires
export const GENDER_MODULE = require('../../models/gender.onnx') as number;

const INPUT_SIZE = 96;

// InsightFace genderage expects raw 0-255 RGB (std = 1/255 cancels our /255).
const MEAN: RGBTriplet = [0, 0, 0];
const STD: RGBTriplet = [1 / 255, 1 / 255, 1 / 255];

export type Gender = 'female' | 'male';

export interface GenderResult {
  gender: Gender;
  confidence: number;
}

/**
 * Gender classifier (InsightFace genderage, ≈1.3 MB). We use only its gender
 * head — gender is a robust binary task even though the model's age head is
 * weak (age comes from FairFace instead).
 * Input  [1,3,96,96] float32 raw 0-255 RGB.
 * Output [1,3] = [female_logit, male_logit, age]. Index 1 = male (verified).
 */
export class GenderModel {
  constructor(private readonly session: InferenceSession) {}

  async predict(faceImageUri: string): Promise<GenderResult> {
    const input = await imageUriToFloat32Array(
      faceImageUri,
      INPUT_SIZE,
      INPUT_SIZE,
      MEAN,
      STD,
    );
    return this.predictFromTensorData(input);
  }

  async predictFromTensorData(input: Float32Array): Promise<GenderResult> {
    const inputName = this.session.inputNames[0] as string;
    const outputName = this.session.outputNames[0] as string;
    const tensor = makeNCHWTensor(input, INPUT_SIZE, INPUT_SIZE);
    const results = await this.session.run({ [inputName]: tensor });
    const output = results[outputName];
    if (!output) {
      throw new Error('GenderModel: model produced no output');
    }
    const out = toFloat32Array(output.data);
    const probs = softmax(new Float32Array([out[0] as number, out[1] as number]));
    const male = (probs[1] as number) >= (probs[0] as number);
    return {
      gender: male ? 'male' : 'female',
      confidence: male ? (probs[1] as number) : (probs[0] as number),
    };
  }
}

export const GENDER_INPUT_SIZE = INPUT_SIZE;
