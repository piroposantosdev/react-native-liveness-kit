import { AGE_GENDER_MODULE } from '../models/AgeGenderModel';
import { FACE_DETECTOR_MODULE } from '../models/FaceDetectorModel';
import { FACE_EMBEDDING_MODULE } from '../models/FaceEmbeddingModel';
import { FACE_LANDMARKS_MODULE } from '../models/FaceLandmarksModel';
import { GENDER_MODULE } from '../models/GenderModel';
import { LIVENESS_MODULE_1, LIVENESS_MODULE_2 } from '../models/LivenessModel';
import { preloadModelSession } from '../hooks/useModelSession';

/**
 * Starts loading all ONNX models into the shared session cache.
 * Call this once at app startup (e.g. in App.tsx useEffect).
 * The returned Promise resolves when every model is ready;
 * you do not need to await it — loading happens in the background
 * and any component that mounts later will find sessions already cached.
 */
export function preloadAllModels(): Promise<void> {
  return Promise.all([
    preloadModelSession(FACE_DETECTOR_MODULE),
    preloadModelSession(LIVENESS_MODULE_1),
    preloadModelSession(LIVENESS_MODULE_2),
    preloadModelSession(AGE_GENDER_MODULE),
    preloadModelSession(GENDER_MODULE),
    preloadModelSession(FACE_EMBEDDING_MODULE),
    preloadModelSession(FACE_LANDMARKS_MODULE),
  ]).then(() => undefined);
}
