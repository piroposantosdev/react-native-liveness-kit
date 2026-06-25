import {
  Baby,
  ImageIcon,
  Mars,
  SwitchCamera,
  User,
  UserX,
  Venus,
} from 'lucide-react-native';
import React, { useCallback, useMemo, useRef, useState } from 'react';
import {
  ActivityIndicator,
  Image,
  LayoutChangeEvent,
  StyleSheet,
  Text,
  TouchableOpacity,
  View,
} from 'react-native';
import { launchImageLibrary, type Asset } from 'react-native-image-picker';
import {
  Camera,
  useCameraDevice,
  useCameraFormat,
  useCameraPermission,
} from 'react-native-vision-camera';

import { useAgeEstimation } from '../hooks/useAgeEstimation';
import type {
  AgeEstimationProps,
  AgeEstimationResult,
  AgeGroup,
  Gender,
} from '../types';

const AGE_GROUP_LABEL: Record<AgeGroup, string> = {
  child: 'Child',
  teen: 'Teen',
  young_adult: 'Young Adult',
  adult: 'Adult',
  senior: 'Senior',
};

const AGE_GROUP_COLOR: Record<AgeGroup, string> = {
  child: '#60A5FA',
  teen: '#34D399',
  young_adult: '#A78BFA',
  adult: '#6C63FF',
  senior: '#9CA3AF',
};

const GENDER_LABEL: Record<Gender, string> = {
  male: 'Male',
  female: 'Female',
};

interface LoadedImage {
  uri: string;
  width: number;
  height: number;
}

type Phase = 'camera' | 'analyzing' | 'results';

function FaceResultCard({ r }: { r: AgeEstimationResult }) {
  const ageConf = Math.round(r.confidence * 100);
  const genderConf = Math.round(r.genderConfidence * 100);
  const iconColor = AGE_GROUP_COLOR[r.ageGroup];
  const AgeIcon = r.ageGroup === 'child' ? Baby : User;
  const GenderIcon = r.gender === 'male' ? Mars : Venus;
  return (
    <View style={styles.resultRow}>
      <View style={[styles.resultIconWrap, { borderColor: iconColor }]}>
        <AgeIcon size={26} color={iconColor} strokeWidth={1.5} />
      </View>
      <View style={styles.resultInfo}>
        <View style={styles.resultAgeRow}>
          <GenderIcon size={15} color="#BBBBBB" strokeWidth={2} />
          <Text style={styles.resultAge}>
            {'  '}{GENDER_LABEL[r.gender]}  ·  {r.confidenceInterval.min}–{r.confidenceInterval.max} yrs
          </Text>
        </View>
        <Text style={styles.resultGroup}>
          {AGE_GROUP_LABEL[r.ageGroup]}  ·  {ageConf}% age confidence  ·  {genderConf}% gender
        </Text>
      </View>
    </View>
  );
}

const AgeEstimationImpl: React.FC<AgeEstimationProps> = ({
  onResult,
  onError,
  onNoFaceDetected,
  confidenceThreshold = 0.25,
  maxFaces = 5,
  showPreview = true,
  style,
}) => {
  const { isLoading: modelsLoading, error: modelError, analyze } = useAgeEstimation();
  const { hasPermission, requestPermission } = useCameraPermission();
  const [cameraPosition, setCameraPosition] = useState<'front' | 'back'>('front');
  const device = useCameraDevice(cameraPosition);
  // Smallest usable format — face detector runs at 640 px internally; a small
  // source photo decodes much faster than a 4K default capture.
  const format = useCameraFormat(device, [
    { photoResolution: { width: 640, height: 480 } },
  ]);
  const cameraRef = useRef<Camera>(null);
  const [cameraReady, setCameraReady] = useState(false);
  const onCameraInitialized = useCallback(() => setCameraReady(true), []);

  const [phase, setPhase] = useState<Phase>('camera');
  const [image, setImage] = useState<LoadedImage | null>(null);
  const [results, setResults] = useState<AgeEstimationResult[]>([]);
  const [previewLayout, setPreviewLayout] = useState({ width: 0, height: 0 });

  const runAnalysis = useCallback(
    async (loaded: LoadedImage) => {
      setPhase('analyzing');
      setResults([]);
      try {
        // EXIF-correct the dimensions: takePhoto()/gallery often report raw
        // (landscape) sizes for a portrait image. The detector and the preview
        // overlay both need the real rendered dimensions, or the face box lands
        // off the face.
        const corrected = await new Promise<{ width: number; height: number }>((resolve) => {
          Image.getSize(
            loaded.uri,
            (width, height) => resolve({ width, height }),
            () => resolve({ width: loaded.width, height: loaded.height }),
          );
        });
        const fixed: LoadedImage = { ...loaded, ...corrected };
        setImage(fixed);

        const found = await analyze(fixed.uri, fixed.width, fixed.height, {
          confidenceThreshold,
          maxFaces,
        });
        setResults(found);
        setPhase('results');
        if (found.length === 0) {
          onNoFaceDetected?.();
        }
        onResult(found);
      } catch (e) {
        setPhase('camera');
        onError({
          code: 'INFERENCE_FAILED',
          message: e instanceof Error ? e.message : String(e),
        });
      }
    },
    [analyze, confidenceThreshold, maxFaces, onResult, onError, onNoFaceDetected],
  );

  const acceptAsset = useCallback(
    (asset: Asset | undefined) => {
      if (!asset?.uri) return;
      const loaded: LoadedImage = {
        uri: asset.uri,
        width: asset.width ?? 0,
        height: asset.height ?? 0,
      };
      setImage(loaded);
      void runAnalysis(loaded);
    },
    [runAnalysis],
  );

  const handleCapture = useCallback(async () => {
    if (!cameraRef.current) return;
    try {
      const photo = await cameraRef.current.takePhoto({
        flash: 'off',
        enableShutterSound: false,
      });
      const uri = photo.path.startsWith('file://') ? photo.path : `file://${photo.path}`;
      const loaded: LoadedImage = { uri, width: photo.width, height: photo.height };
      setImage(loaded);
      void runAnalysis(loaded);
    } catch (e) {
      onError({
        code: 'IMAGE_LOAD_FAILED',
        message: e instanceof Error ? e.message : 'Failed to take photo.',
      });
    }
  }, [runAnalysis, onError]);

  const handleGallery = useCallback(async () => {
    const result = await launchImageLibrary({ mediaType: 'photo', quality: 1 });
    if (result.didCancel) return;
    if (result.errorCode) {
      onError({
        code: 'GALLERY_PERMISSION_DENIED',
        message: result.errorMessage ?? 'Failed to open gallery.',
      });
      return;
    }
    acceptAsset(result.assets?.[0]);
  }, [onError, acceptAsset]);

  const handleFlip = useCallback(() => {
    setCameraReady(false);
    setCameraPosition((p) => (p === 'front' ? 'back' : 'front'));
  }, []);

  const reset = useCallback(() => {
    setImage(null);
    setResults([]);
    setPhase('camera');
  }, []);

  const onPreviewLayout = useCallback((e: LayoutChangeEvent) => {
    const { width, height } = e.nativeEvent.layout;
    setPreviewLayout({ width, height });
  }, []);

  const modelErrorShown = useMemo(() => modelError !== null, [modelError]);

  // The preview uses resizeMode="contain", so the image is letterboxed inside
  // the wrapper. Map detector boxes (in image-pixel space) onto the ACTUAL
  // rendered image rect — not the wrapper — accounting for the fit scale and
  // the centering offset, or the boxes drift off the face. Declared before any
  // early return so the hook order stays stable across renders.
  const overlay = useMemo(() => {
    if (!image || image.width <= 0 || image.height <= 0) return null;
    const { width: cw, height: ch } = previewLayout;
    if (cw <= 0 || ch <= 0) return null;
    const imgAspect = image.width / image.height;
    const contAspect = cw / ch;
    let renderW: number;
    let renderH: number;
    if (imgAspect > contAspect) {
      renderW = cw;
      renderH = cw / imgAspect;
    } else {
      renderH = ch;
      renderW = ch * imgAspect;
    }
    return {
      scale: renderW / image.width, // === renderH / image.height (uniform)
      offsetX: (cw - renderW) / 2,
      offsetY: (ch - renderH) / 2,
    };
  }, [image, previewLayout]);

  if (modelsLoading) {
    return (
      <View style={[styles.container, styles.center, style]}>
        <ActivityIndicator size="large" color="#6C63FF" />
        <Text style={styles.loadingText}>Loading models…</Text>
      </View>
    );
  }

  if (modelErrorShown) {
    return (
      <View style={[styles.container, styles.center, style]}>
        <Text style={styles.errorText}>
          Failed to load models: {modelError?.message}
        </Text>
      </View>
    );
  }

  if (!hasPermission) {
    return (
      <View style={[styles.container, styles.center, style]}>
        <Text style={styles.permTitle}>Camera Access Needed</Text>
        <Text style={styles.permSub}>Allow camera to analyze faces in real time</Text>
        <TouchableOpacity style={styles.permButton} onPress={() => void requestPermission()}>
          <Text style={styles.permButtonText}>Grant Permission</Text>
        </TouchableOpacity>
        <TouchableOpacity style={styles.galleryFallback} onPress={handleGallery}>
          <ImageIcon size={16} color="#888888" strokeWidth={1.5} />
          <Text style={styles.galleryFallbackText}>  Pick from Gallery instead</Text>
        </TouchableOpacity>
      </View>
    );
  }

  return (
    <View style={[styles.container, style]}>
      {/* ─── Camera view ─── */}
      {phase === 'camera' && (
        <>
          {device ? (
            <Camera
              ref={cameraRef}
              style={StyleSheet.absoluteFill}
              device={device}
              format={format}
              isActive
              photo
              onInitialized={onCameraInitialized}
            />
          ) : (
            <View style={[StyleSheet.absoluteFill, styles.center]}>
              <Text style={styles.loadingText}>Camera unavailable</Text>
            </View>
          )}

          <View style={styles.cameraOverlay} pointerEvents="box-none">
            <TouchableOpacity style={styles.flipButton} onPress={handleFlip}>
              <SwitchCamera size={22} color="#FFFFFF" strokeWidth={1.8} />
            </TouchableOpacity>

            <View style={styles.cameraFooter}>
              <TouchableOpacity style={styles.galleryButton} onPress={handleGallery}>
                <ImageIcon size={26} color="#FFFFFF" strokeWidth={1.5} />
                <Text style={styles.galleryButtonText}>Gallery</Text>
              </TouchableOpacity>

              <TouchableOpacity
                style={[styles.captureButton, (!device || !cameraReady) && styles.captureButtonDisabled]}
                onPress={handleCapture}
                disabled={!device || !cameraReady}
              >
                <View style={styles.captureInner} />
              </TouchableOpacity>

              <View style={styles.footerSpacer} />
            </View>
          </View>
        </>
      )}

      {/* ─── Analyzing overlay ─── */}
      {phase === 'analyzing' && (
        <>
          {image && (
            <Image
              source={{ uri: image.uri }}
              style={StyleSheet.absoluteFill}
              resizeMode="cover"
              blurRadius={4}
            />
          )}
          <View style={[StyleSheet.absoluteFill, styles.analyzeOverlay]}>
            <ActivityIndicator size="large" color="#6C63FF" />
            <Text style={styles.loadingText}>Analyzing…</Text>
          </View>
        </>
      )}

      {/* ─── Results view ─── */}
      {phase === 'results' && (
        <View style={styles.resultArea}>
          {showPreview && image && (
            <View style={styles.previewWrapper} onLayout={onPreviewLayout}>
              <Image
                source={{ uri: image.uri }}
                style={styles.preview}
                resizeMode="contain"
              />
              {overlay &&
                results.map((r) => (
                  <View
                    key={r.faceIndex}
                    style={[
                      styles.faceBox,
                      {
                        left: overlay.offsetX + r.boundingBox.x * overlay.scale,
                        top: overlay.offsetY + r.boundingBox.y * overlay.scale,
                        width: r.boundingBox.width * overlay.scale,
                        height: r.boundingBox.height * overlay.scale,
                      },
                    ]}
                  >
                    <View style={styles.badge}>
                      <Text style={styles.badgeText}>
                        {r.gender === 'male' ? '♂' : '♀'} {r.confidenceInterval.min}–{r.confidenceInterval.max}
                      </Text>
                    </View>
                  </View>
                ))}
            </View>
          )}

          <View style={styles.resultList}>
            {results.length === 0 ? (
              <View style={styles.noFaceBox}>
                <UserX size={48} color="#555555" strokeWidth={1.2} />
                <Text style={styles.noFaceText}>No face detected</Text>
                <Text style={styles.noFaceSub}>
                  Make sure the face is clearly visible and well lit
                </Text>
              </View>
            ) : (
              results.map((r) => <FaceResultCard key={r.faceIndex} r={r} />)
            )}
          </View>

          <TouchableOpacity style={styles.resetButton} onPress={reset}>
            <Text style={styles.resetText}>Analyze Another Photo</Text>
          </TouchableOpacity>
        </View>
      )}
    </View>
  );
};

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: '#000000' },
  center: { flex: 1, justifyContent: 'center', alignItems: 'center' },
  loadingText: { color: '#FFFFFF', fontSize: 16, marginTop: 12, textAlign: 'center' },
  errorText: { color: '#FF6B6B', fontSize: 15, textAlign: 'center', padding: 24 },

  // Permission screen
  permTitle: { color: '#FFFFFF', fontSize: 22, fontWeight: '700', marginBottom: 10 },
  permSub: { color: '#888888', fontSize: 14, marginBottom: 28, textAlign: 'center', paddingHorizontal: 32 },
  permButton: {
    backgroundColor: '#6C63FF',
    paddingVertical: 14,
    paddingHorizontal: 32,
    borderRadius: 14,
    marginBottom: 16,
  },
  permButtonText: { color: '#FFFFFF', fontSize: 16, fontWeight: '600' },
  galleryFallback: { flexDirection: 'row', alignItems: 'center', paddingVertical: 12 },
  galleryFallbackText: { color: '#888888', fontSize: 15 },

  // Camera overlay
  cameraOverlay: {
    ...StyleSheet.absoluteFillObject,
    justifyContent: 'space-between',
  },
  flipButton: {
    alignSelf: 'flex-end',
    margin: 16,
    marginTop: 52,
    width: 44,
    height: 44,
    borderRadius: 22,
    backgroundColor: 'rgba(0,0,0,0.55)',
    justifyContent: 'center',
    alignItems: 'center',
  },
  cameraFooter: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingHorizontal: 32,
    paddingBottom: 48,
  },
  galleryButton: { alignItems: 'center', width: 64 },
  galleryButtonText: { color: '#FFFFFF', fontSize: 11, marginTop: 4, opacity: 0.85 },
  captureButton: {
    width: 76,
    height: 76,
    borderRadius: 38,
    borderWidth: 4,
    borderColor: '#FFFFFF',
    justifyContent: 'center',
    alignItems: 'center',
    backgroundColor: 'transparent',
  },
  captureButtonDisabled: {
    borderColor: 'rgba(255,255,255,0.3)',
    opacity: 0.4,
  },
  captureInner: {
    width: 58,
    height: 58,
    borderRadius: 29,
    backgroundColor: '#FFFFFF',
  },
  footerSpacer: { width: 64 },

  // Analyzing overlay
  analyzeOverlay: {
    backgroundColor: 'rgba(0,0,0,0.65)',
    justifyContent: 'center',
    alignItems: 'center',
  },

  // Results
  resultArea: { flex: 1, backgroundColor: '#0A0A0A', padding: 16 },
  previewWrapper: {
    width: '100%',
    aspectRatio: 3 / 4,
    backgroundColor: '#000000',
    borderRadius: 12,
    overflow: 'hidden',
    position: 'relative',
  },
  preview: { width: '100%', height: '100%' },
  faceBox: {
    position: 'absolute',
    borderWidth: 2,
    borderColor: '#6C63FF',
    borderRadius: 4,
  },
  badge: {
    position: 'absolute',
    top: -24,
    left: 0,
    backgroundColor: '#6C63FF',
    paddingHorizontal: 6,
    paddingVertical: 2,
    borderRadius: 6,
  },
  badgeText: { color: '#FFFFFF', fontSize: 12, fontWeight: '700' },
  resultList: { marginTop: 16 },
  resultRow: {
    flexDirection: 'row',
    alignItems: 'center',
    backgroundColor: '#1A1A1A',
    borderRadius: 12,
    padding: 14,
    marginBottom: 10,
  },
  resultIconWrap: {
    width: 50,
    height: 50,
    borderRadius: 25,
    borderWidth: 1.5,
    justifyContent: 'center',
    alignItems: 'center',
    marginRight: 14,
    backgroundColor: 'rgba(255,255,255,0.04)',
  },
  resultInfo: { flex: 1 },
  resultAgeRow: { flexDirection: 'row', alignItems: 'center' },
  resultAge: { color: '#FFFFFF', fontSize: 17, fontWeight: '700' },
  resultGroup: { color: '#666666', fontSize: 12, marginTop: 4 },
  noFaceBox: { alignItems: 'center', paddingVertical: 32, gap: 12 },
  noFaceText: { color: '#FFFFFF', fontSize: 17, fontWeight: '600', textAlign: 'center' },
  noFaceSub: { color: '#777777', fontSize: 13, marginTop: 8, textAlign: 'center' },
  resetButton: {
    marginTop: 'auto',
    backgroundColor: '#6C63FF',
    paddingVertical: 16,
    borderRadius: 14,
    alignItems: 'center',
  },
  resetText: { color: '#FFFFFF', fontSize: 16, fontWeight: '600' },
});

export const AgeEstimation = React.memo(AgeEstimationImpl);
AgeEstimation.displayName = 'AgeEstimation';
