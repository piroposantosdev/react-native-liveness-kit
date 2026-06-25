import React, { useCallback, useState } from 'react';
import { StyleSheet, Text, View } from 'react-native';
import {
  AgeEstimation,
  type AgeEstimationError,
  type AgeEstimationResult,
} from 'react-native-liveness-kit';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';

import type { RootStackParamList } from '../App';

type Props = NativeStackScreenProps<RootStackParamList, 'Age'>;

export function AgeScreen(_props: Props): React.JSX.Element {
  const [noFace, setNoFace] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const onResult = useCallback((results: AgeEstimationResult[]) => {
    setNoFace(false);
    setErrorMsg(null);
    // Results are also rendered inside the component itself.
    if (results.length > 0) {
      // eslint-disable-next-line no-console
      console.log('Age results:', results);
    }
  }, []);

  const onError = useCallback((error: AgeEstimationError) => {
    setErrorMsg(`[${error.code}] ${error.message}`);
  }, []);

  const onNoFaceDetected = useCallback(() => {
    setNoFace(true);
  }, []);

  return (
    <View style={styles.container}>
      <AgeEstimation
        mode="both"
        onResult={onResult}
        onError={onError}
        onNoFaceDetected={onNoFaceDetected}
      />
      {noFace && <Text style={styles.notice}>No face detected in the image</Text>}
      {errorMsg && <Text style={styles.error}>{errorMsg}</Text>}
    </View>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: '#0A0A0A' },
  notice: {
    color: '#F2C037',
    textAlign: 'center',
    padding: 12,
    fontSize: 15,
  },
  error: { color: '#FF6B6B', textAlign: 'center', padding: 12, fontSize: 14 },
});
