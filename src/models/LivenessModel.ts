import type { InferenceSession } from 'onnxruntime-react-native';

import type { LivenessRawResult } from '../types';
import { imageUriToFloat32Array } from '../utils/imagePreprocessor';
import { makeNCHWTensor, softmax, toFloat32Array } from '../utils/tensorUtils';

// Two FASNet (Silent-Face-Anti-Spoofing) models run on two crop scales of the
// same face; the final score is a weighted average of their "real" scores.
// eslint-disable-next-line @typescript-eslint/no-var-requires
export const LIVENESS_MODULE_1 = require('../../models/liveness_1.onnx') as number;
// eslint-disable-next-line @typescript-eslint/no-var-requires
export const LIVENESS_MODULE_2 = require('../../models/liveness_2.onnx') as number;

const INPUT_SIZE = 80;

// MiniFASNet output: 0=spoof(print), 1=real/live, 2=spoof(replay).
// Confirmed by yakhyo/face-anti-spoofing inference code: label==1 → Real.
const REAL_CLASS = 1;
const SPOOF_CLASS = 0;

// MiniFASNet expects BGR uint8 values in [0, 255] (no /255 normalization).
// std=1/255 combined with the internal /255 in imageUriToFloat32Array gives
// the pixel value back: (pixel/255) / (1/255) = pixel.
const FASNET_MEAN: [number, number, number] = [0, 0, 0];
const FASNET_STD: [number, number, number] = [1 / 255, 1 / 255, 1 / 255];

// Weights for combining the two models, per the spec.
const WEIGHT_1 = 0.6;
const WEIGHT_2 = 0.4;

function runFasNet(
  session: InferenceSession,
  input: Float32Array,
): Promise<{ real: number; spoof: number }> {
  const inputName = session.inputNames[0] as string;
  const outputName = session.outputNames[0] as string;
  const tensor = makeNCHWTensor(input, INPUT_SIZE, INPUT_SIZE);
  return session.run({ [inputName]: tensor }).then((results) => {
    const output = results[outputName];
    if (!output) {
      throw new Error('LivenessModel: model produced no output');
    }
    const probs = softmax(toFloat32Array(output.data));
    return {
      real: (probs[REAL_CLASS] as number) ?? 0,
      spoof: (probs[SPOOF_CLASS] as number) ?? 0,
    };
  });
}

/**
 * Silent-face anti-spoofing using two FASNet models. The caller provides two
 * face-crop URIs (the same face cropped at two scales, e.g. tight and with
 * margin), each resized to 80x80. Scores are combined as
 * `0.6 * real_1 + 0.4 * real_2`.
 */
export class LivenessModel {
  constructor(
    private readonly session1: InferenceSession,
    private readonly session2: InferenceSession,
  ) {}

  async predict(scale1Uri: string, scale2Uri: string): Promise<LivenessRawResult> {
    const [input1, input2] = await Promise.all([
      imageUriToFloat32Array(scale1Uri, INPUT_SIZE, INPUT_SIZE, FASNET_MEAN, FASNET_STD, true),
      imageUriToFloat32Array(scale2Uri, INPUT_SIZE, INPUT_SIZE, FASNET_MEAN, FASNET_STD, true),
    ]);
    return this.predictFromTensorData(input1, input2);
  }

  async predictFromTensorData(
    input1: Float32Array,
    input2: Float32Array,
  ): Promise<LivenessRawResult> {
    const [r1, r2] = await Promise.all([
      runFasNet(this.session1, input1),
      runFasNet(this.session2, input2),
    ]);

    const realScore = WEIGHT_1 * r1.real + WEIGHT_2 * r2.real;
    const spoofScore = WEIGHT_1 * r1.spoof + WEIGHT_2 * r2.spoof;

    return {
      realScore,
      spoofScore,
      score: realScore,
      isLive: realScore > spoofScore,
    };
  }
}

export const LIVENESS_INPUT_SIZE = INPUT_SIZE;
