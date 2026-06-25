import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  ActivityIndicator,
  Alert,
  Modal,
  StyleSheet,
  Text,
  TouchableOpacity,
  View,
} from 'react-native';
import RNFS from 'react-native-fs';
import {
  Camera,
  useCameraDevice,
  useCameraPermission,
} from 'react-native-vision-camera';
import {
  GestureType,
  GestureVerification,
  type GestureVerificationError,
  type GestureVerificationResult,
} from 'react-native-liveness-kit';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';

import type { RootStackParamList } from '../App';

type Props = NativeStackScreenProps<RootStackParamList, 'Gesture'>;

type Step = 'enroll' | 'verify';


export function GestureScreen({ navigation }: Props): React.JSX.Element {
  const { hasPermission, requestPermission } = useCameraPermission();
  const device = useCameraDevice('front');
  const cameraRef = useRef<Camera>(null);

  const [step, setStep] = useState<Step>('enroll');
  const [referenceBase64, setReferenceBase64] = useState<string | null>(null);
  const [capturing, setCapturing] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
  const [result, setResult] = useState<GestureVerificationResult | null>(null);

  useEffect(() => {
    if (!hasPermission) {
      void requestPermission();
    }
  }, [hasPermission, requestPermission]);

  const captureReference = useCallback(async () => {
    if (!cameraRef.current || capturing) {
      return;
    }
    setCapturing(true);
    try {
      const photo = await cameraRef.current.takePhoto({ flash: 'off' });
      const filePath = photo.path.replace('file://', '');
      const base64 = await RNFS.readFile(filePath, 'base64');
      setReferenceBase64(base64);
      setStep('verify');
    } catch (e) {
      Alert.alert('Error', `Failed to capture photo: ${String(e)}`);
    } finally {
      setCapturing(false);
    }
  }, [capturing]);

  const showToast = useCallback((msg: string) => {
    setToast(msg);
    setTimeout(() => setToast(null), 1200);
  }, []);

  const onSuccess = useCallback((r: GestureVerificationResult) => {
    setResult(r);
  }, []);

  const onFailure = useCallback(
    (error: GestureVerificationError) => {
      Alert.alert('Verification failed', `[${error.code}] ${error.message}`, [
        { text: 'OK', onPress: () => navigation.goBack() },
      ]);
    },
    [navigation],
  );

  const onGestureComplete = useCallback(
    (gesture: GestureType) => {
      showToast(`✓ ${gesture} done`);
    },
    [showToast],
  );

  if (step === 'enroll') {
    if (!device) {
      return (
        <View style={[styles.container, styles.center]}>
          <ActivityIndicator color="#6C63FF" size="large" />
          <Text style={styles.text}>Initialising camera…</Text>
        </View>
      );
    }
    return (
      <View style={styles.container}>
        <Camera
          ref={cameraRef}
          style={StyleSheet.absoluteFill}
          device={device}
          isActive
          photo
        />
        <View style={styles.enrollOverlay} pointerEvents="box-none">
          <Text style={styles.enrollTitle}>Step 1: Reference photo</Text>
          <Text style={styles.enrollSubtitle}>
            Centre your face and take your enrolment photo
          </Text>
          <TouchableOpacity
            style={styles.captureButton}
            onPress={captureReference}
            disabled={capturing}
          >
            {capturing ? (
              <ActivityIndicator color="#FFFFFF" />
            ) : (
              <Text style={styles.captureButtonText}>Use this photo</Text>
            )}
          </TouchableOpacity>
        </View>
      </View>
    );
  }

  return (
    <View style={styles.container}>
      {referenceBase64 && (
        <GestureVerification
          referenceImageBase64={referenceBase64}
          onSuccess={onSuccess}
          onFailure={onFailure}
          onGestureComplete={onGestureComplete}
          identityThreshold={0.35}
          debug
        />
      )}

      {toast && (
        <View style={styles.toast} pointerEvents="none">
          <Text style={styles.toastText}>{toast}</Text>
        </View>
      )}

      <Modal visible={result !== null} transparent animationType="slide">
        <View style={styles.modalBackdrop}>
          <View style={styles.modalCard}>
            <Text style={styles.modalTitle}>
              {result?.passed ? '✅ Verified' : '⚠️ Incomplete'}
            </Text>
            <Text style={styles.modalRow}>
              Identity confidence:{' '}
              {Math.round((result?.identityConfidence ?? 0) * 100)}%
            </Text>
            <Text style={styles.modalRow}>
              Duration: {result?.totalDurationMs ?? 0} ms
            </Text>
            {result?.gestures.map((g) => (
              <Text key={g.type} style={styles.modalGesture}>
                {g.completed ? '✓' : '✗'} {g.type} ·{' '}
                {Math.round(g.identitySimilarity * 100)}%
              </Text>
            ))}
            <TouchableOpacity
              style={styles.modalButton}
              onPress={() => {
                setResult(null);
                navigation.goBack();
              }}
            >
              <Text style={styles.modalButtonText}>Done</Text>
            </TouchableOpacity>
          </View>
        </View>
      </Modal>
    </View>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: '#000000' },
  center: { justifyContent: 'center', alignItems: 'center' },
  text: { color: '#FFFFFF', marginTop: 12 },
  enrollOverlay: {
    ...StyleSheet.absoluteFillObject,
    justifyContent: 'flex-end',
    alignItems: 'center',
    padding: 24,
  },
  enrollTitle: { color: '#FFFFFF', fontSize: 20, fontWeight: '700' },
  enrollSubtitle: {
    color: '#CCCCCC',
    fontSize: 14,
    textAlign: 'center',
    marginTop: 8,
    marginBottom: 24,
  },
  captureButton: {
    backgroundColor: '#6C63FF',
    paddingVertical: 16,
    paddingHorizontal: 40,
    borderRadius: 30,
    marginBottom: 32,
  },
  captureButtonText: { color: '#FFFFFF', fontSize: 16, fontWeight: '700' },
  toast: {
    position: 'absolute',
    top: 80,
    alignSelf: 'center',
    backgroundColor: 'rgba(46,204,113,0.95)',
    paddingHorizontal: 18,
    paddingVertical: 10,
    borderRadius: 20,
  },
  toastText: { color: '#FFFFFF', fontWeight: '700' },
  modalBackdrop: {
    flex: 1,
    backgroundColor: 'rgba(0,0,0,0.7)',
    justifyContent: 'flex-end',
  },
  modalCard: {
    backgroundColor: '#161616',
    borderTopLeftRadius: 24,
    borderTopRightRadius: 24,
    padding: 28,
  },
  modalTitle: { color: '#FFFFFF', fontSize: 24, fontWeight: '700', marginBottom: 16 },
  modalRow: { color: '#DDDDDD', fontSize: 15, marginBottom: 6 },
  modalGesture: { color: '#999999', fontSize: 14, marginTop: 4 },
  modalButton: {
    backgroundColor: '#6C63FF',
    borderRadius: 14,
    paddingVertical: 16,
    alignItems: 'center',
    marginTop: 24,
  },
  modalButtonText: { color: '#FFFFFF', fontSize: 16, fontWeight: '700' },
});
