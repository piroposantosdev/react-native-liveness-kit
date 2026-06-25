import {
  ArrowLeft,
  ArrowRight,
  ArrowUpDown,
  CheckCircle,
  Eye,
  Hand,
  Smile,
  Sparkles,
  ThumbsUp,
  type LucideIcon,
} from 'lucide-react-native';
import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ActivityIndicator,
  Image,
  StyleSheet,
  Text,
  View,
} from 'react-native';
import {
  Camera,
  useCameraDevice,
  useCameraFormat,
  useCameraPermission,
} from 'react-native-vision-camera';

import { useGestureVerification } from '../hooks/useGestureVerification';
import {
  GestureType,
  type GestureOutcome,
  type GestureVerificationProps,
  type Landmark,
} from '../types';
import {
  calculateMAR,
  detectGesture,
  estimateHeadPose,
  eyeOpenness,
  lipCurvature,
  smileRatio,
  TemporalGestureTracker,
} from '../utils/gestureAnalyzer';

const CAPTURE_INTERVAL_MS = 300;

// How long (ms) to wait at the start of each delta-based gesture (SMILE,
// OPEN_MOUTH, TURN_*) for the user to settle into their neutral expression.
// For turns, this window ensures the face is centered before detection starts,
// preventing the previous turn from immediately triggering the next gesture.
const CALIBRATION_MS = 2500;
// BLINK calibration is shorter: user just needs to hold eyes open for 1.5 s so
// we can capture the minimum open-eye EAR, then they close on cue.
const BLINK_CALIBRATION_MS = 1500;
const DELTA_GESTURES = new Set<GestureType>([
  GestureType.BLINK,
  GestureType.SMILE,
  GestureType.OPEN_MOUTH,
  GestureType.TURN_LEFT,
  GestureType.TURN_RIGHT,
]);
const TURN_GESTURES = new Set<GestureType>([GestureType.TURN_LEFT, GestureType.TURN_RIGHT]);

/** Human-readable metric for the debug overlay, per gesture. */
function gestureMetric(gesture: GestureType, landmarks: Landmark[]): string {
  switch (gesture) {
    case GestureType.SMILE:
      return `sr ${smileRatio(landmarks).toFixed(2)} mar ${calculateMAR(landmarks).toFixed(2)} curv ${lipCurvature(landmarks).toFixed(3)}`;
    case GestureType.OPEN_MOUTH:
      return `mar ${calculateMAR(landmarks).toFixed(2)}`;
    case GestureType.BLINK:
      return `open ${eyeOpenness(landmarks).toFixed(3)}`;
    case GestureType.TURN_LEFT:
    case GestureType.TURN_RIGHT:
    case GestureType.NOD:
      return `yaw ${estimateHeadPose(landmarks).yaw.toFixed(0)} pitch ${estimateHeadPose(
        landmarks,
      ).pitch.toFixed(0)}`;
    default:
      return '-';
  }
}

const GESTURE_ICON: Record<GestureType, LucideIcon> = {
  [GestureType.SMILE]: Smile,
  [GestureType.BLINK]: Eye,
  [GestureType.OPEN_MOUTH]: Smile,
  [GestureType.TURN_LEFT]: ArrowLeft,
  [GestureType.TURN_RIGHT]: ArrowRight,
  [GestureType.NOD]: ArrowUpDown,
  [GestureType.RAISE_HAND]: Hand,
  [GestureType.THUMBS_UP]: ThumbsUp,
  [GestureType.PEACE_SIGN]: Sparkles,
};

const GESTURE_META: Record<GestureType, { instruction: string }> = {
  [GestureType.SMILE]: { instruction: 'Smile broadly' },
  [GestureType.BLINK]: { instruction: 'Close your eyes and hold' },
  [GestureType.OPEN_MOUTH]: { instruction: 'Open your mouth wide' },
  [GestureType.TURN_LEFT]: { instruction: 'Turn your head to the left' },
  [GestureType.TURN_RIGHT]: { instruction: 'Turn your head to the right' },
  [GestureType.NOD]: { instruction: 'Nod your head (yes)' },
  [GestureType.RAISE_HAND]: { instruction: 'Raise your hand' },
  [GestureType.THUMBS_UP]: { instruction: 'Thumbs up' },
  [GestureType.PEACE_SIGN]: { instruction: 'Peace sign' },
};

const TEMPORAL_GESTURES = new Set<GestureType>([GestureType.NOD]);
const MOTION_FALLBACK_GESTURES = new Set<GestureType>([
  GestureType.RAISE_HAND,
  GestureType.THUMBS_UP,
  GestureType.PEACE_SIGN,
]);

function shuffle<T>(arr: T[]): T[] {
  const out = [...arr];
  for (let i = out.length - 1; i > 0; i -= 1) {
    const j = Math.floor(Math.random() * (i + 1));
    const tmp = out[i] as T;
    out[i] = out[j] as T;
    out[j] = tmp;
  }
  return out;
}

// Full pool of gestures with on-device model support.
// When no `gestures` prop is passed, 3 are picked at random each session.
const GESTURE_POOL = [
  GestureType.BLINK,
  GestureType.SMILE,
  GestureType.OPEN_MOUTH,
  GestureType.TURN_LEFT,
  GestureType.TURN_RIGHT,
];

const GestureVerificationImpl: React.FC<GestureVerificationProps> = ({
  referenceImageBase64,
  gestures,
  onSuccess,
  onFailure,
  onGestureComplete,
  onProgress,
  identityThreshold = 0.45,
  gestureHoldFrames = 1,
  timeoutPerGestureMs = 20000,
  randomizeOrder = false,
  debug = false,
  style,
}) => {
  const { hasPermission, requestPermission } = useCameraPermission();
  const device = useCameraDevice('front');
  const format = useCameraFormat(device, [
    { photoResolution: { width: 640, height: 480 } },
  ]);
  const verifier = useGestureVerification();

  const gestureList = useMemo(() => {
    if (gestures && gestures.length > 0) {
      return randomizeOrder ? shuffle(gestures) : gestures;
    }
    // Default: always pick 3 different gestures at random from the full pool.
    return shuffle(GESTURE_POOL).slice(0, 3);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []); // intentionally no deps — list is fixed for the lifetime of this component instance

  const cameraRef = useRef<Camera>(null);
  const [cameraReady, setCameraReady] = useState(false);
  const [referenceReady, setReferenceReady] = useState(false);
  const [currentIndex, setCurrentIndex] = useState(0);
  const [statusText, setStatusText] = useState('Loading models…');
  const [showCheck, setShowCheck] = useState(false);
  // 0–1 progress toward the gesture threshold (used by the live metric bar).
  const [metricProgress, setMetricProgress] = useState(0);

  const onCameraInitialized = useCallback(() => setCameraReady(true), []);
  const [debugText, setDebugText] = useState('');

  const framesRef = useRef(0);
  const outcomesRef = useRef<GestureOutcome[]>([]);
  const holdCountRef = useRef(0);
  const lastSimRef = useRef<number | null>(null);
  // Baseline face width (bounding-box px) tracked during TURN calibration.
  // Max value seen (most-frontal) becomes the reference for narrowing detection.
  const faceWidthBaselineRef = useRef<number | null>(null);
  // Max open-eye EAR observed during BLINK calibration (eyes held open).
  // After calibration, fire when EAR drops well below this (lids closing).
  const earBaselineRef = useRef<number | null>(null);
  // Neutral smile baseline (min mouth-corner span / IOD seen while relaxed).
  // A smile fires when smileRatio (or MAR) rises above its baseline by the delta.
  const smileRatioBaselineRef = useRef(Infinity);
  // Neutral mouth-open baseline (min MAR seen while the mouth is closed).
  // OPEN_MOUTH fires when MAR rises above this baseline by the trigger delta.
  const marBaselineRef = useRef(Infinity);
  const trackerRef = useRef<TemporalGestureTracker | null>(null);
  const motionFramesRef = useRef(0);
  const gestureStartRef = useRef(0);
  const startTimeRef = useRef(0);
  const busyRef = useRef(false);
  const finishedRef = useRef(false);
  const indexRef = useRef(0);
  const intervalRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const timeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const stopLoops = useCallback(() => {
    if (intervalRef.current) {
      clearInterval(intervalRef.current);
      intervalRef.current = null;
    }
    if (timeoutRef.current) {
      clearTimeout(timeoutRef.current);
      timeoutRef.current = null;
    }
  }, []);

  const finishFailure = useCallback<GestureVerificationProps['onFailure']>(
    (err) => {
      if (finishedRef.current) {
        return;
      }
      finishedRef.current = true;
      stopLoops();
      onFailure(err);
    },
    [onFailure, stopLoops],
  );

  const finishSuccess = useCallback(() => {
    if (finishedRef.current) {
      return;
    }
    finishedRef.current = true;
    stopLoops();
    const outcomes = outcomesRef.current;
    const completed = outcomes.filter((o) => o.completed);
    const identityConfidence =
      completed.length > 0
        ? completed.reduce((sum, o) => sum + o.identitySimilarity, 0) / completed.length
        : 0;
    onSuccess({
      passed: completed.length === gestureList.length,
      identityConfidence,
      gestures: outcomes,
      totalDurationMs: Date.now() - startTimeRef.current,
    });
  }, [gestureList.length, onSuccess, stopLoops]);

  const resetGestureState = useCallback((gesture: GestureType) => {
    holdCountRef.current = 0;
    motionFramesRef.current = 0;
    lastSimRef.current = null;
    smileRatioBaselineRef.current = Infinity;
    marBaselineRef.current = Infinity;
    faceWidthBaselineRef.current = null;
    earBaselineRef.current = null;
    trackerRef.current = TEMPORAL_GESTURES.has(gesture)
      ? new TemporalGestureTracker(gesture, gestureHoldFrames)
      : null;
    gestureStartRef.current = Date.now();
    if (MOTION_FALLBACK_GESTURES.has(gesture)) {
      // eslint-disable-next-line no-console
      console.warn(
        `[liveness-kit] Gesture "${gesture}" has no embedded hand model; ` +
          'using a motion-based fallback. Treat this gesture as optional.',
      );
    }
  }, [gestureHoldFrames]);

  const advanceTimeout = useCallback(
    (gesture: GestureType) => {
      if (timeoutRef.current) {
        clearTimeout(timeoutRef.current);
      }
      timeoutRef.current = setTimeout(() => {
        finishFailure({
          code: 'TIMEOUT',
          message: `Tempo esgotado para o gesto "${gesture}".`,
        });
      }, timeoutPerGestureMs);
    },
    [timeoutPerGestureMs, finishFailure],
  );

  // Permission bootstrap.
  useEffect(() => {
    if (!hasPermission) {
      requestPermission()
        .then((granted) => {
          if (!granted) {
            finishFailure({
              code: 'CAMERA_PERMISSION_DENIED',
              message: 'Permissão de câmera negada.',
            });
          }
        })
        .catch(() =>
          finishFailure({
            code: 'CAMERA_PERMISSION_DENIED',
            message: 'Falha ao solicitar permissão de câmera.',
          }),
        );
    }
  }, [hasPermission, requestPermission, finishFailure]);

  useEffect(() => {
    if (verifier.error) {
      finishFailure({
        code: 'MODEL_LOAD_FAILED',
        message: `Falha ao carregar modelos: ${verifier.error.message}`,
      });
    }
  }, [verifier.error, finishFailure]);

  // Compute the reference embedding once models are loaded.
  useEffect(() => {
    if (verifier.isLoading || referenceReady || finishedRef.current) {
      return;
    }
    let cancelled = false;
    setStatusText('Processing reference photo…');
    // setReferenceImage materializes the base64 to a file and derives the real
    // dimensions itself, so we pass 0/0 here.
    verifier
      .setReferenceImage(referenceImageBase64, 0, 0)
      .then(() => {
        if (!cancelled) {
          setReferenceReady(true);
        }
      })
      .catch((e: unknown) => {
        const detail = e instanceof Error ? e.message : String(e);
        finishFailure({
          code: 'REFERENCE_FACE_NOT_FOUND',
          message: `Reference photo failed: ${detail}`,
        });
      });
    return () => {
      cancelled = true;
    };
  }, [verifier, referenceImageBase64, referenceReady, finishFailure]);

  const completeCurrentGesture = useCallback(
    (gesture: GestureType, similarity: number) => {
      outcomesRef.current.push({
        type: gesture,
        completed: true,
        identitySimilarity: similarity,
        durationMs: Date.now() - gestureStartRef.current,
      });
      onGestureComplete?.(gesture, indexRef.current);
      onProgress?.(indexRef.current + 1, gestureList.length);

      setShowCheck(true);
      setTimeout(() => setShowCheck(false), 700);

      const next = indexRef.current + 1;
      if (next >= gestureList.length) {
        finishSuccess();
        return;
      }
      indexRef.current = next;
      setCurrentIndex(next);
      const nextGesture = gestureList[next] as GestureType;
      resetGestureState(nextGesture);
      advanceTimeout(nextGesture);
    },
    [
      gestureList,
      onGestureComplete,
      onProgress,
      finishSuccess,
      resetGestureState,
      advanceTimeout,
    ],
  );

  const processOneFrame = useCallback(async () => {
    if (busyRef.current || finishedRef.current || !cameraRef.current) {
      return;
    }
    busyRef.current = true;
    try {
      const gesture = gestureList[indexRef.current] as GestureType;
      const photo = await cameraRef.current.takePhoto({
        flash: 'off',
        enableShutterSound: false,
      });
      framesRef.current += 1;
      const uri = photo.path.startsWith('file://') ? photo.path : `file://${photo.path}`;
      const frame = await verifier.analyzeLandmarks(uri, photo.width, photo.height);

      if (finishedRef.current) {
        return;
      }

      // For delta-based gestures: compute calibration state before debug.
      const gestureElapsed = Date.now() - gestureStartRef.current;
      const calibDuration = gesture === GestureType.BLINK ? BLINK_CALIBRATION_MS : CALIBRATION_MS;
      const isCalibrating = DELTA_GESTURES.has(gesture) && gestureElapsed < calibDuration;

      if (debug) {
        let metric: string;
        if (frame && TURN_GESTURES.has(gesture)) {
          const base = faceWidthBaselineRef.current ?? frame.faceWidth;
          const narrowing = 1 - frame.faceWidth / base;
          metric = `fw ${frame.faceWidth.toFixed(0)} base ${base.toFixed(0)} narrow ${(narrowing * 100).toFixed(0)}%` +
            (isCalibrating ? ' [CAL]' : '');
        } else if (frame && gesture === GestureType.BLINK) {
          metric = `open ${eyeOpenness(frame.landmarks).toFixed(3)}`;
        } else if (frame && gesture === GestureType.OPEN_MOUTH) {
          metric = `mar ${calculateMAR(frame.landmarks).toFixed(2)}`;
        } else {
          metric = frame ? gestureMetric(gesture, frame.landmarks) : '-';
        }
        let baseStr = '';
        if (DELTA_GESTURES.has(gesture) && frame) {
          if (gesture === GestureType.BLINK) {
            if (earBaselineRef.current !== null) {
              baseStr = ` openBase:${earBaselineRef.current.toFixed(3)}`;
            }
          } else if (gesture === GestureType.SMILE) {
            if (Number.isFinite(smileRatioBaselineRef.current)) {
              baseStr = ` srBase:${smileRatioBaselineRef.current.toFixed(2)}`;
            }
          } else if (gesture === GestureType.OPEN_MOUTH) {
            if (Number.isFinite(marBaselineRef.current)) {
              baseStr = ` marBase:${marBaselineRef.current.toFixed(2)}`;
            }
          }
        }
        const simStr =
          lastSimRef.current !== null
            ? ` sim:${lastSimRef.current.toFixed(2)}(need${identityThreshold})`
            : '';
        setDebugText(
          `frames:${framesRef.current} face:${frame ? 'Y' : 'N'} ` +
            `${gesture}:${metric}${baseStr} hold:${holdCountRef.current}${simStr}` +
            (isCalibrating ? ' CAL' : ''),
        );
      }

      if (!frame) {
        setStatusText('Move closer to the camera');
        setMetricProgress(0);
        holdCountRef.current = 0;
        return;
      }

      // Update the live metric progress bar for the current gesture.
      switch (gesture) {
        case GestureType.BLINK: {
          if (isCalibrating || earBaselineRef.current === null) {
            setMetricProgress(0);
          } else {
            // Fills as eye openness drops toward 30% below the open maximum (lids closing).
            const open = eyeOpenness(frame.landmarks);
            const drop = (earBaselineRef.current - open) / (earBaselineRef.current * 0.30);
            setMetricProgress(Math.min(1, Math.max(0, drop)));
          }
          break;
        }
        case GestureType.TURN_LEFT:
        case GestureType.TURN_RIGHT: {
          if (isCalibrating || faceWidthBaselineRef.current === null) {
            setMetricProgress(0);
          } else {
            const narrowing = 1 - frame.faceWidth / faceWidthBaselineRef.current;
            setMetricProgress(Math.min(1, Math.max(0, narrowing / 0.12)));
          }
          break;
        }
        case GestureType.SMILE: {
          if (isCalibrating || !Number.isFinite(smileRatioBaselineRef.current)) {
            setMetricProgress(0);
          } else {
            const sr = smileRatio(frame.landmarks);
            setMetricProgress(Math.min(1, Math.max(0, (sr - smileRatioBaselineRef.current) / 0.10)));
          }
          break;
        }
        case GestureType.OPEN_MOUTH: {
          if (isCalibrating || !Number.isFinite(marBaselineRef.current)) {
            setMetricProgress(0);
          } else {
            // Fills as MAR rises above the closed-mouth baseline (mouth opening).
            const mar = calculateMAR(frame.landmarks);
            setMetricProgress(Math.min(1, Math.max(0, (mar - marBaselineRef.current) / 0.25)));
          }
          break;
        }
        default:
          setMetricProgress(0);
      }

      // Delta-gesture calibration: during the first CALIBRATION_MS of each
      // delta-based gesture, accumulate the neutral baseline and do NOT fire.
      if (isCalibrating) {
        if (TURN_GESTURES.has(gesture)) {
          faceWidthBaselineRef.current = Math.max(
            faceWidthBaselineRef.current ?? 0,
            frame.faceWidth,
          );
          setStatusText('Center your face and look straight ahead…');
        } else if (gesture === GestureType.BLINK) {
          // Track the MAX eye openness while eyes are held open = open reference.
          earBaselineRef.current = Math.max(
            earBaselineRef.current ?? 0,
            eyeOpenness(frame.landmarks),
          );
          setStatusText('Keep your eyes open and look straight ahead…');
        } else {
          // SMILE / OPEN_MOUTH: settle the neutral (relaxed) baselines at their minima.
          const sr = smileRatio(frame.landmarks);
          const mar = calculateMAR(frame.landmarks);
          smileRatioBaselineRef.current = Math.min(smileRatioBaselineRef.current, sr);
          marBaselineRef.current = Math.min(marBaselineRef.current, mar);
          setStatusText(
            gesture === GestureType.OPEN_MOUTH
              ? 'Close your mouth and look straight…'
              : 'Relax your face, look straight ahead…',
          );
        }
        return;
      }

      let satisfied = false;

      if (TEMPORAL_GESTURES.has(gesture) && trackerRef.current) {
        satisfied = trackerRef.current.update(frame.landmarks);
      } else if (MOTION_FALLBACK_GESTURES.has(gesture)) {
        // Fallback heuristic: any sustained presence for a few frames counts.
        motionFramesRef.current += 1;
        satisfied = motionFramesRef.current >= gestureHoldFrames * 2;
      } else if (gesture === GestureType.BLINK) {
        // Eye openness (lid gap ÷ IOD) drops when the lids close. Keep adapting the
        // open reference upward (running max) so a brief mis-calibration self-heals,
        // then fire when the current openness falls to ≤55% of that open maximum.
        const open = eyeOpenness(frame.landmarks);
        if (earBaselineRef.current === null || open > earBaselineRef.current) {
          earBaselineRef.current = open;
        }
        const ref = earBaselineRef.current;
        // The "with attention" mesh tracks the lids precisely, so a closed eye
        // drops openness 40-60%. Fire on a 30% drop from the running open-maximum,
        // single frame (capturing two consecutive closed frames at the takePhoto
        // rate is unreliable).
        const eyesClosed = ref > 0 && open < ref * 0.7;
        holdCountRef.current = eyesClosed ? holdCountRef.current + 1 : 0;
        satisfied = holdCountRef.current >= 1;
      } else {
        let instant: boolean;
        if (gesture === GestureType.TURN_LEFT || gesture === GestureType.TURN_RIGHT) {
          // Baseline is the max (most-frontal) face width captured during calibration.
          // Fire on a 12% narrowing (~25–30° turn) — easy to reach while staying in frame.
          const baseline = faceWidthBaselineRef.current ?? frame.faceWidth;
          const narrowing = 1 - frame.faceWidth / baseline;
          instant = narrowing > 0.12;
        } else if (gesture === GestureType.SMILE) {
          // Mouth-corner span (61↔291) ÷ IOD rises in a smile. Small delta so a
          // light smile is enough.
          const sr = smileRatio(frame.landmarks);
          instant =
            Number.isFinite(smileRatioBaselineRef.current) &&
            sr > smileRatioBaselineRef.current + 0.03;
        } else if (gesture === GestureType.OPEN_MOUTH) {
          // Inner-lip gap (13↔14) MAR rises when the jaw drops. Fire on a modest
          // rise above the closed baseline, or a low absolute open level.
          const mar = calculateMAR(frame.landmarks);
          const marFired =
            Number.isFinite(marBaselineRef.current) &&
            mar > marBaselineRef.current + 0.08;
          instant = marFired || mar > 0.22;
        } else {
          instant = detectGesture(
            gesture,
            frame.landmarks,
            frame.faceWidth,
            frame.faceHeight,
          );
        }
        holdCountRef.current = instant ? holdCountRef.current + 1 : 0;
        satisfied = holdCountRef.current >= gestureHoldFrames;
      }

      setStatusText(GESTURE_META[gesture].instruction);

      if (!satisfied) {
        return;
      }

      // Gesture performed — verify identity. We ALWAYS compute the real ArcFace
      // cosine similarity so the reported confidence is honest (the old code
      // faked it as the threshold for bypass gestures, which is why confidence
      // was always pinned at exactly the threshold, e.g. 20%).
      //
      // BLINK and TURN only *bypass the gate*: a closed/rotated face legitimately
      // scores lower against a frontal reference, and those gestures are already
      // strong anti-spoof (a flat photo can't blink or turn). SMILE and OPEN_MOUTH
      // stay gated since the face is frontal and ArcFace is accurate there.
      const BYPASS_IDENTITY = new Set<GestureType>([
        GestureType.BLINK,
        GestureType.TURN_LEFT,
        GestureType.TURN_RIGHT,
      ]);
      let similarity: number;
      try {
        similarity = await verifier.matchIdentity(uri, frame.faceBox, frame.landmarks);
      } catch {
        similarity = 0;
      }
      const identityOk = BYPASS_IDENTITY.has(gesture) || similarity >= identityThreshold;
      if (finishedRef.current) {
        return;
      }
      if (debug) {
        setDebugText(
          `frames:${framesRef.current} GESTURE OK ${gesture} ` +
            `sim:${similarity.toFixed(2)} (>=${identityThreshold})`,
        );
      }
      lastSimRef.current = similarity;
      if (identityOk) {
        lastSimRef.current = null;
        completeCurrentGesture(gesture, similarity);
      } else {
        setStatusText(
          `Face not recognised (${(similarity * 100).toFixed(0)}%) — try again`,
        );
        holdCountRef.current = 0;
        motionFramesRef.current = 0;
        trackerRef.current = TEMPORAL_GESTURES.has(gesture)
          ? new TemporalGestureTracker(gesture, gestureHoldFrames)
          : null;
      }
    } catch (e) {
      // Single-frame error — keep the loop alive, but surface it in debug so a
      // persistent failure (e.g. model/inference error) is visible, not silent.
      if (debug) {
        const msg = e instanceof Error ? e.message : String(e);
        // eslint-disable-next-line no-console
        console.warn('[liveness-kit] frame error:', msg);
        setDebugText(`frames:${framesRef.current} ERR: ${msg.slice(0, 120)}`);
      }
    } finally {
      busyRef.current = false;
    }
  }, [
    gestureList,
    verifier,
    gestureHoldFrames,
    identityThreshold,
    completeCurrentGesture,
    debug,
  ]);

  // Start gesture loop once camera + models + reference are all ready.
  // Wait for onInitialized so the first takePhoto lands on a live sensor.
  useEffect(() => {
    if (
      verifier.isLoading ||
      !referenceReady ||
      !hasPermission ||
      !device ||
      !cameraReady ||
      finishedRef.current
    ) {
      return;
    }
    startTimeRef.current = Date.now();
    indexRef.current = 0;
    setCurrentIndex(0);
    outcomesRef.current = [];
    const first = gestureList[0] as GestureType;
    resetGestureState(first);
    setStatusText(GESTURE_META[first].instruction);
    onProgress?.(0, gestureList.length);

    intervalRef.current = setInterval(() => {
      void processOneFrame();
    }, CAPTURE_INTERVAL_MS);
    advanceTimeout(first);

    return () => {
      stopLoops();
    };
  }, [
    verifier.isLoading,
    referenceReady,
    hasPermission,
    device,
    cameraReady,
    gestureList,
    resetGestureState,
    advanceTimeout,
    processOneFrame,
    onProgress,
    stopLoops,
  ]);

  useEffect(() => () => stopLoops(), [stopLoops]);

  const referenceThumbUri = useMemo(
    () =>
      referenceImageBase64.startsWith('data:')
        ? referenceImageBase64
        : `data:image/jpeg;base64,${referenceImageBase64}`,
    [referenceImageBase64],
  );

  if (verifier.isLoading || !referenceReady) {
    return (
      <View style={[styles.container, styles.center, style]}>
        <ActivityIndicator size="large" color="#6C63FF" />
        <Text style={styles.loadingText}>{statusText}</Text>
      </View>
    );
  }

  if (!device) {
    return (
      <View style={[styles.container, styles.center, style]}>
        <Text style={styles.loadingText}>Front camera unavailable</Text>
      </View>
    );
  }

  const currentGesture = gestureList[currentIndex] as GestureType;
  const meta = GESTURE_META[currentGesture];

  const barColor = metricProgress >= 1 ? '#2ECC71' : metricProgress > 0.6 ? '#F2C037' : '#6C63FF';

  return (
    <View style={[styles.container, style]}>
      <Camera
        ref={cameraRef}
        style={StyleSheet.absoluteFill}
        device={device}
        format={format}
        isActive={!finishedRef.current}
        photo
        onInitialized={onCameraInitialized}
      />

      {!cameraReady && (
        <View style={[styles.checkOverlay, { backgroundColor: 'rgba(0,0,0,0.7)' }]}>
          <ActivityIndicator size="large" color="#6C63FF" />
          <Text style={[styles.loadingText, { marginTop: 12 }]}>Starting camera…</Text>
        </View>
      )}

      <Image source={{ uri: referenceThumbUri }} style={styles.referenceThumb} />

      {debug ? (
        <View style={styles.debugBox} pointerEvents="none">
          <Text style={styles.debugText}>{debugText || 'aguardando frames...'}</Text>
        </View>
      ) : null}

      {showCheck ? (
        <View style={styles.checkOverlay} pointerEvents="none">
          <CheckCircle size={120} color="#2ECC71" strokeWidth={1.2} />
        </View>
      ) : null}

      <View style={styles.card}>
        {React.createElement(GESTURE_ICON[currentGesture] as LucideIcon, {
          size: 52,
          color: '#FFFFFF',
          strokeWidth: 1.4,
          style: styles.gestureIconEl,
        })}
        <Text style={styles.gestureInstruction}>{meta.instruction}</Text>

        {/* Live metric bar — fills toward 100% as the gesture is performed */}
        <View style={styles.metricBarBg}>
          <View style={[styles.metricBarFill, { width: `${Math.round(metricProgress * 100)}%`, backgroundColor: barColor }]} />
        </View>

        <Text style={styles.gestureStatus}>{statusText}</Text>
        <Text style={styles.gestureProgress}>
          {currentIndex + 1} of {gestureList.length} gestures
        </Text>
      </View>
    </View>
  );
};

const styles = StyleSheet.create({
  debugBox: {
    position: 'absolute',
    top: 50,
    left: 16,
    backgroundColor: 'rgba(0,0,0,0.7)',
    paddingHorizontal: 10,
    paddingVertical: 6,
    borderRadius: 8,
  },
  debugText: { color: '#0F0', fontSize: 12, fontFamily: 'Courier' },
  container: { flex: 1, backgroundColor: '#000000' },
  center: { justifyContent: 'center', alignItems: 'center' },
  loadingText: { color: '#FFFFFF', marginTop: 16, fontSize: 16, textAlign: 'center' },
  referenceThumb: {
    position: 'absolute',
    top: 50,
    right: 20,
    width: 50,
    height: 50,
    borderRadius: 25,
    borderWidth: 2,
    borderColor: '#6C63FF',
  },
  checkOverlay: {
    ...StyleSheet.absoluteFillObject,
    justifyContent: 'center',
    alignItems: 'center',
  },
  checkMarkPlaceholder: {},
  card: {
    position: 'absolute',
    left: 16,
    right: 16,
    bottom: 32,
    backgroundColor: 'rgba(10,10,10,0.85)',
    borderRadius: 20,
    padding: 24,
    alignItems: 'center',
  },
  gestureIconEl: { marginBottom: 12 },
  gestureInstruction: { color: '#FFFFFF', fontSize: 22, fontWeight: '700' },
  gestureStatus: { color: '#BBBBBB', fontSize: 15, marginTop: 8, textAlign: 'center' },
  gestureProgress: { color: '#6C63FF', fontSize: 14, marginTop: 12, fontWeight: '600' },
  metricBarBg: {
    width: '100%',
    height: 6,
    backgroundColor: 'rgba(255,255,255,0.15)',
    borderRadius: 3,
    marginTop: 16,
    overflow: 'hidden',
  },
  metricBarFill: {
    height: '100%',
    borderRadius: 3,
  },
});

export const GestureVerification = React.memo(GestureVerificationImpl);
GestureVerification.displayName = 'GestureVerification';
