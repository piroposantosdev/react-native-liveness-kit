import type { InferenceSession } from 'onnxruntime-react-native';

import type { Landmark } from '../types';
import { imageUriToFloat32Array } from '../utils/imagePreprocessor';
import { makeNHWCTensor, toFloat32Array } from '../utils/tensorUtils';

// eslint-disable-next-line @typescript-eslint/no-var-requires
export const FACE_LANDMARKS_MODULE = require('../../models/face_landmarks.onnx') as number;

const INPUT_SIZE = 256;
const NUM_POINTS = 478;

export interface LandmarkResult {
  /** 478 landmarks in pixel coordinates of the 256px crop (0..INPUT_SIZE). */
  landmarks: Landmark[];
  /** Width/height of the crop the landmarks are expressed in. */
  cropSize: number;
}

/**
 * MediaPipe **Face Mesh V2 "with attention"** (FaceLandmarker) dense-landmark
 * regressor — the model bundled in Google's `face_landmarker.task`, converted
 * to ONNX via tf2onnx.
 *
 * Input  [1,256,256,3] float32, RGB **channels-last (NHWC)**, scaled to 0-1.
 * Outputs (three tensors): the landmark tensor is `[1,1,1,1434]` = 478 (x,y,z)
 * triplets in **pixel coordinates of the 256×256 crop**; plus a presence score
 * and a secondary flag we ignore. We pick the landmark tensor by length (1434).
 *
 * Unlike the base 468 mesh, the "with attention" sub-models refine the eye,
 * lip and iris regions at high resolution, so the eyelid points (159/145,
 * 386/374…) genuinely converge on blink and the lip points separate on jaw
 * open — making geometric EAR/MAR reliable.
 */
export class FaceLandmarksModel {
  constructor(private readonly session: InferenceSession) {}

  async detect(faceImageUri: string): Promise<LandmarkResult> {
    // NHWC, 0-1, no mean/std, no BGR.
    const input = await imageUriToFloat32Array(
      faceImageUri,
      INPUT_SIZE,
      INPUT_SIZE,
      [0, 0, 0],
      [1, 1, 1],
      false,
      'nhwc',
    );
    return this.detectFromTensorData(input);
  }

  async detectFromTensorData(input: Float32Array): Promise<LandmarkResult> {
    const inputName = this.session.inputNames[0] as string;
    const tensor = makeNHWCTensor(input, INPUT_SIZE, INPUT_SIZE);
    const results = await this.session.run({ [inputName]: tensor });

    // Pick the landmark tensor (478*3 = 1434 values) among the model's outputs.
    let data: Float32Array | null = null;
    for (const name of this.session.outputNames) {
      const out = results[name];
      if (out && out.data.length >= NUM_POINTS * 3) {
        data = toFloat32Array(out.data);
        break;
      }
    }
    if (!data) {
      throw new Error('FaceLandmarksModel: no landmark output (expected 1434 values)');
    }

    const count = Math.min(NUM_POINTS, Math.floor(data.length / 3));
    const landmarks: Landmark[] = [];
    for (let i = 0; i < count; i += 1) {
      // Coordinates are already in 256-crop pixels.
      landmarks.push({
        x: data[i * 3] as number,
        y: data[i * 3 + 1] as number,
        z: data[i * 3 + 2] as number,
      });
    }

    return { landmarks, cropSize: INPUT_SIZE };
  }
}

export const FACE_LANDMARKS_INPUT_SIZE = INPUT_SIZE;
export const FACE_LANDMARKS_NUM_POINTS = NUM_POINTS;
