import type { InferenceSession } from 'onnxruntime-react-native';

import type { RGBTriplet } from '../types';
import { imageUriToFloat32Array } from '../utils/imagePreprocessor';
import { l2Normalize, makeNCHWTensor, toFloat32Array } from '../utils/tensorUtils';

// eslint-disable-next-line @typescript-eslint/no-var-requires
export const FACE_EMBEDDING_MODULE = require('../../models/face_embedding.onnx') as number;

const INPUT_SIZE = 112;
const MEAN: RGBTriplet = [0.5, 0.5, 0.5];
const STD: RGBTriplet = [0.5, 0.5, 0.5];

/**
 * ArcFace embedding model. Input [1,3,112,112] float32 normalized to [-1,1]
 * via mean/std = 0.5. Output: a 512-D embedding which we L2-normalize so
 * cosine similarity is well-conditioned.
 */
export class FaceEmbeddingModel {
  constructor(private readonly session: InferenceSession) {}

  async embed(faceImageUri: string): Promise<Float32Array> {
    // InsightFace ArcFace models are trained with OpenCV (BGR) preprocessing.
    // Passing RGB channels causes BN statistics mismatch → near-random embeddings.
    const input = await imageUriToFloat32Array(
      faceImageUri,
      INPUT_SIZE,
      INPUT_SIZE,
      MEAN,
      STD,
      true, // bgrOrder
    );
    return this.embedFromTensorData(input);
  }

  async embedFromTensorData(input: Float32Array): Promise<Float32Array> {
    const inputName = this.session.inputNames[0] as string;
    const outputName = this.session.outputNames[0] as string;
    const tensor = makeNCHWTensor(input, INPUT_SIZE, INPUT_SIZE);
    const results = await this.session.run({ [inputName]: tensor });
    const output = results[outputName];
    if (!output) {
      throw new Error('FaceEmbeddingModel: model produced no output');
    }
    return l2Normalize(toFloat32Array(output.data));
  }
}

export const FACE_EMBEDDING_INPUT_SIZE = INPUT_SIZE;
