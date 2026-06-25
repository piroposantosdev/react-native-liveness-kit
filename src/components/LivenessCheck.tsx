import { X } from 'lucide-react-native';
import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  ActivityIndicator,
  Dimensions,
  StyleSheet,
  Text,
  TouchableOpacity,
  View,
} from 'react-native';
import {
  Camera,
  useCameraDevice,
  useCameraFormat,
  useCameraPermission,
} from 'react-native-vision-camera';

import { useLiveness } from '../hooks/useLiveness';
import type { LivenessCheckProps } from '../types';

const { width: SCREEN_W, height: SCREEN_H } = Dimensions.get('window');
const OVAL_W = (SCREEN_W * 2) / 3;
const OVAL_H = OVAL_W * 1.35;

const CAPTURE_INTERVAL_MS = 300;


function ovalColor(progress: number, faceDetected: boolean): string {
  if (!faceDetected) return '#777777';
  if (progress <= 0) return '#F2C037';
  const g = Math.round(195 + progress * 60);
  const r = Math.round(242 - progress * 166);
  return `rgb(${r}, ${Math.min(g, 220)}, 55)`;
}

const LivenessCheckImpl: React.FC<LivenessCheckProps> = ({
  onSuccess,
  onFailure,
  onProgress,
  threshold = 0.75,
  requiredFrames = 3,
  timeoutMs = 30000,
  debug = false,
  style,
}) => {
  const { hasPermission, requestPermission } = useCameraPermission();
  const device = useCameraDevice('front');
  // Prefer the smallest available photo format — face detector and FASNet only
  // need 640 px; smaller photo = faster JPEG decode = faster per-frame inference.
  const format = useCameraFormat(device, [
    { photoResolution: { width: 640, height: 480 } },
  ]);
  const { isLoading, error, analyzeFrame } = useLiveness();
  const cameraRef = useRef<Camera>(null);

  const [cameraReady, setCameraReady] = useState(false);
  const [faceDetected, setFaceDetected] = useState(false);
  const [progress, setProgress] = useState(0);
  const [instruction, setInstruction] = useState('Loading models…');
  const [debugText, setDebugText] = useState('');

  const onCameraInitialized = useCallback(() => setCameraReady(true), []);

  const totalFramesRef = useRef(0);   // every photo taken
  const faceFramesRef = useRef(0);    // frames where a face was detected
  const scoreSumRef = useRef(0);      // sum of scores for face-detected frames
  const startTimeRef = useRef(0);
  const busyRef = useRef(false);
  const finishedRef = useRef(false);
  const timeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const intervalRef = useRef<ReturnType<typeof setInterval> | null>(null);

  const clearTimers = useCallback(() => {
    if (timeoutRef.current) { clearTimeout(timeoutRef.current); timeoutRef.current = null; }
    if (intervalRef.current) { clearInterval(intervalRef.current); intervalRef.current = null; }
  }, []);

  // Always concludes via onSuccess — isLive carries the verdict.
  // onFailure is reserved for hard errors (camera, models) or absolute timeout
  // (could not collect enough frames at all).
  const finishWithVerdict = useCallback(
    (isLive: boolean, avgScore: number, frameCount: number) => {
      if (finishedRef.current) return;
      finishedRef.current = true;
      clearTimers();
      onSuccess({
        isLive,
        confidence: avgScore,
        frameCount,
        durationMs: Date.now() - startTimeRef.current,
      });
    },
    [onSuccess, clearTimers],
  );

  const finishFailure = useCallback<LivenessCheckProps['onFailure']>(
    (err) => {
      if (finishedRef.current) return;
      finishedRef.current = true;
      clearTimers();
      onFailure(err);
    },
    [onFailure, clearTimers],
  );

  // Permission bootstrap.
  useEffect(() => {
    if (!hasPermission) {
      requestPermission()
        .then((granted) => {
          if (!granted) finishFailure({ code: 'CAMERA_PERMISSION_DENIED', message: 'Camera permission denied.' });
        })
        .catch(() => finishFailure({ code: 'CAMERA_PERMISSION_DENIED', message: 'Failed to request camera permission.' }));
    }
  }, [hasPermission, requestPermission, finishFailure]);

  useEffect(() => {
    if (error) finishFailure({ code: 'MODEL_LOAD_FAILED', message: `Failed to load models: ${error.message}` });
  }, [error, finishFailure]);

  const processOneFrame = useCallback(async () => {
    if (busyRef.current || finishedRef.current || isLoading || !cameraRef.current) return;
    busyRef.current = true;
    try {
      const photo = await cameraRef.current.takePhoto({
        flash: 'off',
        enableShutterSound: false,
      });
      totalFramesRef.current += 1;
      const uri = photo.path.startsWith('file://') ? photo.path : `file://${photo.path}`;
      const result = await analyzeFrame(uri, photo.width, photo.height);

      if (finishedRef.current) return;

      if (debug) {
        setDebugText(
          `frames:${totalFramesRef.current} face:${result.faceDetected ? 'Y' : 'N'} ` +
          `score:${result.score !== null ? result.score.toFixed(2) : '-'} ` +
          `collected:${faceFramesRef.current}/${requiredFrames}`,
        );
      }

      if (!result.faceDetected || result.score === null) {
        setFaceDetected(false);
        setInstruction('Position your face in the oval');
        onProgress?.(0);
        return;
      }

      setFaceDetected(true);

      // Accumulate — do NOT reset on low-score frames. Every face frame counts.
      faceFramesRef.current += 1;
      scoreSumRef.current += result.score;

      const p = Math.min(faceFramesRef.current / requiredFrames, 1);
      setProgress(p);
      onProgress?.(p);
      setInstruction('Keep your face still and look at the camera');

      if (faceFramesRef.current >= requiredFrames) {
        const avgScore = scoreSumRef.current / faceFramesRef.current;
        const isLive = avgScore >= threshold;
        finishWithVerdict(isLive, avgScore, faceFramesRef.current);
      }
    } catch {
      // Single-frame error — ignore and continue.
    } finally {
      busyRef.current = false;
    }
  }, [analyzeFrame, threshold, requiredFrames, onProgress, finishWithVerdict, debug, isLoading]);

  // Start capture loop — wait for camera onInitialized so the first takePhoto
  // call lands on a live sensor rather than an unready one.
  useEffect(() => {
    if (isLoading || !hasPermission || !device || !cameraReady || finishedRef.current) return;
    setInstruction('Position your face in the oval');
    startTimeRef.current = Date.now();

    intervalRef.current = setInterval(() => { void processOneFrame(); }, CAPTURE_INTERVAL_MS);

    // Hard timeout: only fires if we genuinely couldn't collect enough frames.
    timeoutRef.current = setTimeout(() => {
      if (faceFramesRef.current > 0) {
        // Collected some frames but not enough — report with what we have.
        const avgScore = scoreSumRef.current / faceFramesRef.current;
        finishWithVerdict(avgScore >= threshold, avgScore, faceFramesRef.current);
      } else {
        finishFailure({ code: 'NO_FACE_DETECTED', message: 'No face detected in time.' });
      }
    }, timeoutMs);

    return () => { clearTimers(); };
  }, [isLoading, hasPermission, device, cameraReady, timeoutMs, threshold, processOneFrame, finishWithVerdict, finishFailure, clearTimers]);

  useEffect(() => () => clearTimers(), [clearTimers]);

  if (isLoading) {
    return (
      <View style={[styles.container, styles.center, style]}>
        <ActivityIndicator size="large" color="#6C63FF" />
        <Text style={styles.loadingText}>Loading models…</Text>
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

  const borderColor = ovalColor(progress, faceDetected);

  return (
    <View style={[styles.container, style]}>
      {/* Camera renders immediately so the sensor warms up before onInitialized fires */}
      <Camera
        ref={cameraRef}
        style={StyleSheet.absoluteFill}
        device={device}
        format={format}
        isActive={!finishedRef.current}
        photo
        onInitialized={onCameraInitialized}
      />

      {!cameraReady ? (
        <View style={[styles.overlay, styles.center]}>
          <ActivityIndicator size="large" color="#6C63FF" />
          <Text style={styles.loadingText}>Starting camera…</Text>
        </View>
      ) : (
        <>
          <View style={styles.overlay} pointerEvents="box-none">
            <View style={[styles.oval, { borderColor, shadowColor: borderColor }]} />
            <Text style={styles.instruction}>{instruction}</Text>
            <Text style={styles.progressText}>{Math.round(progress * 100)}%</Text>
          </View>

          <TouchableOpacity
            style={styles.cancelButton}
            onPress={() => finishFailure({ code: 'TIMEOUT', message: 'Cancelled by user.' })}
            accessibilityLabel="Cancel"
          >
            <X size={20} color="#FFFFFF" strokeWidth={2.5} />
          </TouchableOpacity>

          {debug ? (
            <View style={styles.debugBox} pointerEvents="none">
              <Text style={styles.debugText}>{debugText || 'initializing…'}</Text>
            </View>
          ) : null}
        </>
      )}
    </View>
  );
};

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: '#000000' },
  center: { justifyContent: 'center', alignItems: 'center' },
  loadingText: { color: '#FFFFFF', marginTop: 16, fontSize: 16 },
  overlay: {
    ...StyleSheet.absoluteFillObject,
    justifyContent: 'center',
    alignItems: 'center',
  },
  oval: {
    width: OVAL_W,
    height: OVAL_H,
    borderRadius: OVAL_W,
    borderWidth: 5,
    backgroundColor: 'transparent',
    shadowOpacity: 0.9,
    shadowRadius: 16,
    shadowOffset: { width: 0, height: 0 },
  },
  instruction: {
    position: 'absolute',
    bottom: SCREEN_H * 0.18,
    color: '#FFFFFF',
    fontSize: 17,
    fontWeight: '600',
    textAlign: 'center',
    paddingHorizontal: 24,
  },
  progressText: {
    position: 'absolute',
    bottom: SCREEN_H * 0.12,
    color: '#FFFFFF',
    fontSize: 14,
    opacity: 0.8,
  },
  cancelButton: {
    position: 'absolute',
    top: 50,
    right: 24,
    width: 44,
    height: 44,
    borderRadius: 22,
    backgroundColor: 'rgba(0,0,0,0.5)',
    justifyContent: 'center',
    alignItems: 'center',
  },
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
});

export const LivenessCheck = React.memo(LivenessCheckImpl);
LivenessCheck.displayName = 'LivenessCheck';
