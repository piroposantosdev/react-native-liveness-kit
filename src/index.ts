/* -------------------------------------------------------------------------- */
/*                            Public package surface                          */
/* -------------------------------------------------------------------------- */

// Components
export { LivenessCheck } from './components/LivenessCheck';
export { GestureVerification } from './components/GestureVerification';
export { AgeEstimation } from './components/AgeEstimation';

// Hooks
export { useModelSession, preloadModelSession } from './hooks/useModelSession';
export { useLiveness } from './hooks/useLiveness';
export { useGestureVerification } from './hooks/useGestureVerification';
export { useAgeEstimation } from './hooks/useAgeEstimation';
export type { UseModelSessionResult } from './hooks/useModelSession';
export type { FrameLivenessResult, UseLivenessResult } from './hooks/useLiveness';
export type {
  FrameLandmarks,
  UseGestureVerificationResult,
} from './hooks/useGestureVerification';
export type {
  UseAgeEstimationOptions,
  UseAgeEstimationResult,
} from './hooks/useAgeEstimation';

// Models (advanced / lower-level usage)
export { FaceDetectorModel } from './models/FaceDetectorModel';
export { AgeGenderModel } from './models/AgeGenderModel';
export { GenderModel } from './models/GenderModel';
export { FaceEmbeddingModel } from './models/FaceEmbeddingModel';
export { FaceLandmarksModel } from './models/FaceLandmarksModel';
export { LivenessModel } from './models/LivenessModel';

// Utilities
export { preloadAllModels } from './utils/preloadModels';
export {
  cropAndResize,
  imageUriToFloat32Array,
  rgbaToNCHW,
  softmax,
  cosineSimilarity,
} from './utils/imagePreprocessor';
export {
  calculateEAR,
  calculateAverageEAR,
  calculateMAR,
  calculateMouthWidth,
  calculateInterocularDistance,
  smileRatio,
  estimateHeadPose,
  detectGesture,
  TemporalGestureTracker,
} from './utils/gestureAnalyzer';

// Types & enums
export { GestureType } from './types';
export type {
  BoundingBox,
  Landmark,
  FaceDetection,
  HeadPose,
  Size,
  RGBTriplet,
  LivenessResult,
  LivenessError,
  LivenessCheckProps,
  GestureOutcome,
  GestureVerificationResult,
  GestureVerificationError,
  GestureVerificationProps,
  AgeGroup,
  Gender,
  AgeEstimationResult,
  AgeEstimationError,
  AgeEstimationMode,
  AgeEstimationProps,
  AgeGenderRawResult,
  LivenessRawResult,
  ModelSessionState,
} from './types';
