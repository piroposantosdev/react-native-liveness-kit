import type { ViewStyle } from 'react-native';

/* -------------------------------------------------------------------------- */
/*                              Shared primitives                             */
/* -------------------------------------------------------------------------- */

export interface BoundingBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface Landmark {
  x: number;
  y: number;
  z?: number;
}

export interface FaceDetection {
  boundingBox: BoundingBox;
  confidence: number;
}

export interface HeadPose {
  pitch: number;
  yaw: number;
  roll: number;
}

export interface Size {
  width: number;
  height: number;
}

export type RGBTriplet = [number, number, number];

/* -------------------------------------------------------------------------- */
/*                            Liveness (Feature 1)                            */
/* -------------------------------------------------------------------------- */

export interface LivenessResult {
  isLive: boolean;
  confidence: number;
  frameCount: number;
  durationMs: number;
}

export type LivenessError =
  | { code: 'TIMEOUT'; message: string }
  | { code: 'CAMERA_PERMISSION_DENIED'; message: string }
  | { code: 'NO_FACE_DETECTED'; message: string }
  | { code: 'MODEL_LOAD_FAILED'; message: string };

export interface LivenessCheckProps {
  onSuccess: (result: LivenessResult) => void;
  onFailure: (error: LivenessError) => void;
  onProgress?: (progress: number) => void;
  /** Minimum FASNet real-face score per frame. Default 0.75. Real faces score 0.94-1.0; screen replays score 0.65-0.75. */
  threshold?: number;
  requiredFrames?: number;
  timeoutMs?: number;
  /** Shows an on-screen diagnostic overlay (frames, face, score). */
  debug?: boolean;
  style?: ViewStyle;
}

/* -------------------------------------------------------------------------- */
/*                       Gesture Verification (Feature 2)                     */
/* -------------------------------------------------------------------------- */

export enum GestureType {
  SMILE = 'SMILE',
  BLINK = 'BLINK',
  OPEN_MOUTH = 'OPEN_MOUTH',
  TURN_LEFT = 'TURN_LEFT',
  TURN_RIGHT = 'TURN_RIGHT',
  NOD = 'NOD',
  RAISE_HAND = 'RAISE_HAND',
  THUMBS_UP = 'THUMBS_UP',
  PEACE_SIGN = 'PEACE_SIGN',
}

export interface GestureOutcome {
  type: GestureType;
  completed: boolean;
  identitySimilarity: number;
  durationMs: number;
}

export interface GestureVerificationResult {
  passed: boolean;
  identityConfidence: number;
  gestures: GestureOutcome[];
  totalDurationMs: number;
}

export type GestureVerificationError =
  | { code: 'TIMEOUT'; message: string }
  | { code: 'CAMERA_PERMISSION_DENIED'; message: string }
  | { code: 'NO_FACE_DETECTED'; message: string }
  | { code: 'REFERENCE_FACE_NOT_FOUND'; message: string }
  | { code: 'IDENTITY_MISMATCH'; message: string }
  | { code: 'MODEL_LOAD_FAILED'; message: string };

export interface GestureVerificationProps {
  referenceImageBase64: string;
  gestures?: GestureType[];
  onSuccess: (result: GestureVerificationResult) => void;
  onFailure: (error: GestureVerificationError) => void;
  onGestureComplete?: (gesture: GestureType, index: number) => void;
  onProgress?: (completed: number, total: number) => void;
  identityThreshold?: number;
  gestureHoldFrames?: number;
  timeoutPerGestureMs?: number;
  randomizeOrder?: boolean;
  /** Shows an on-screen diagnostic overlay (frames, face, gesture metric). */
  debug?: boolean;
  style?: ViewStyle;
}

/* -------------------------------------------------------------------------- */
/*                         Age Estimation (Feature 3)                         */
/* -------------------------------------------------------------------------- */

export type AgeGroup = 'child' | 'teen' | 'young_adult' | 'adult' | 'senior';

export type Gender = 'male' | 'female';

export interface AgeEstimationResult {
  estimatedAge: number;
  ageGroup: AgeGroup;
  confidence: number;
  confidenceInterval: { min: number; max: number };
  gender: Gender;
  genderConfidence: number;
  faceIndex: number;
  boundingBox: BoundingBox;
}

export type AgeEstimationError =
  | { code: 'CAMERA_PERMISSION_DENIED'; message: string }
  | { code: 'GALLERY_PERMISSION_DENIED'; message: string }
  | { code: 'IMAGE_LOAD_FAILED'; message: string }
  | { code: 'MODEL_LOAD_FAILED'; message: string }
  | { code: 'INFERENCE_FAILED'; message: string };

export type AgeEstimationMode = 'camera' | 'gallery' | 'both';

export interface AgeEstimationProps {
  mode?: AgeEstimationMode;
  onResult: (results: AgeEstimationResult[]) => void;
  onError: (error: AgeEstimationError) => void;
  onNoFaceDetected?: () => void;
  confidenceThreshold?: number;
  maxFaces?: number;
  showPreview?: boolean;
  style?: ViewStyle;
}

/* -------------------------------------------------------------------------- */
/*                              Model raw outputs                             */
/* -------------------------------------------------------------------------- */

export interface AgeGenderRawResult {
  ageProbabilities: Float32Array;
  genderProbabilities: Float32Array;
  estimatedAge: number;
  ageGroup: AgeGroup;
  confidence: number;
}

export interface LivenessRawResult {
  realScore: number;
  spoofScore: number;
  score: number;
  isLive: boolean;
}

export interface ModelSessionState {
  isLoading: boolean;
  error: Error | null;
}
