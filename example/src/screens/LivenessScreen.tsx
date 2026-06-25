import React, { useCallback, useState } from 'react';
import { Alert, Modal, StyleSheet, Text, TouchableOpacity, View } from 'react-native';
import {
  LivenessCheck,
  type LivenessError,
  type LivenessResult,
} from 'react-native-liveness-kit';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';

import type { RootStackParamList } from '../App';

type Props = NativeStackScreenProps<RootStackParamList, 'Liveness'>;

export function LivenessScreen({ navigation }: Props): React.JSX.Element {
  const [result, setResult] = useState<LivenessResult | null>(null);

  const onSuccess = useCallback((r: LivenessResult) => {
    setResult(r);
  }, []);

  const onFailure = useCallback(
    (error: LivenessError) => {
      Alert.alert('Verification failed', `[${error.code}] ${error.message}`, [
        { text: 'OK', onPress: () => navigation.goBack() },
      ]);
    },
    [navigation],
  );

  const isLive = result?.isLive ?? false;
  const confidence = result?.confidence ?? 0;

  return (
    <View style={styles.container}>
      <LivenessCheck
        onSuccess={onSuccess}
        onFailure={onFailure}
        threshold={0.85}
        requiredFrames={3}
        timeoutMs={30000}
        debug
      />

      <Modal visible={result !== null} transparent animationType="slide">
        <View style={styles.modalBackdrop}>
          <View style={styles.modalCard}>
            {isLive ? (
              <>
                <Text style={styles.modalTitle}>✅ Real Person</Text>
                <Text style={styles.modalSubtitle}>
                  Liveness confirmed — this is a live person.
                </Text>
              </>
            ) : (
              <>
                <Text style={[styles.modalTitle, styles.warningTitle]}>⚠️ Not Live</Text>
                <Text style={styles.modalSubtitle}>
                  A photo, screen or digital image may have been used. Please try
                  again with your live face directly in front of the camera.
                </Text>
              </>
            )}

            <Row label="Is Live" value={isLive ? 'Yes' : 'No'} live={isLive} />
            <Row
              label="Confidence"
              value={`${Math.round(confidence * 100)}%`}
              live={isLive}
            />
            <Row label="Frames" value={String(result?.frameCount ?? 0)} live={isLive} />
            <Row label="Duration" value={`${result?.durationMs ?? 0} ms`} live={isLive} />

            <TouchableOpacity
              style={[styles.modalButton, !isLive && styles.modalButtonWarning]}
              onPress={() => {
                setResult(null);
                navigation.goBack();
              }}
            >
              <Text style={styles.modalButtonText}>{isLive ? 'Done' : 'Try Again'}</Text>
            </TouchableOpacity>
          </View>
        </View>
      </Modal>
    </View>
  );
}

function Row({
  label,
  value,
  live,
}: {
  label: string;
  value: string;
  live: boolean;
}): React.JSX.Element {
  return (
    <View style={styles.row}>
      <Text style={styles.rowLabel}>{label}</Text>
      <Text style={[styles.rowValue, !live && styles.rowValueWarning]}>{value}</Text>
    </View>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: '#000000' },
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
  modalTitle: { color: '#FFFFFF', fontSize: 24, fontWeight: '700', marginBottom: 6 },
  warningTitle: { color: '#F2C037' },
  modalSubtitle: {
    color: '#AAAAAA',
    fontSize: 14,
    lineHeight: 20,
    marginBottom: 16,
  },
  row: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    paddingVertical: 10,
    borderBottomWidth: 1,
    borderBottomColor: '#222222',
  },
  rowLabel: { color: '#999999', fontSize: 15 },
  rowValue: { color: '#FFFFFF', fontSize: 15, fontWeight: '600' },
  rowValueWarning: { color: '#F2C037' },
  modalButton: {
    backgroundColor: '#6C63FF',
    borderRadius: 14,
    paddingVertical: 16,
    alignItems: 'center',
    marginTop: 24,
  },
  modalButtonWarning: { backgroundColor: '#C0392B' },
  modalButtonText: { color: '#FFFFFF', fontSize: 16, fontWeight: '700' },
});
