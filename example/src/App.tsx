import React, { useEffect } from 'react';
import { StatusBar } from 'react-native';
import { SafeAreaProvider } from 'react-native-safe-area-context';
import { NavigationContainer, DefaultTheme } from '@react-navigation/native';
import { createNativeStackNavigator } from '@react-navigation/native-stack';
import { preloadAllModels } from 'react-native-liveness-kit';

import { HomeScreen } from './screens/HomeScreen';
import { LivenessScreen } from './screens/LivenessScreen';
import { GestureScreen } from './screens/GestureScreen';
import { AgeScreen } from './screens/AgeScreen';

export type RootStackParamList = {
  Home: undefined;
  Liveness: undefined;
  Gesture: undefined;
  Age: undefined;
};

const Stack = createNativeStackNavigator<RootStackParamList>();

const navTheme = {
  ...DefaultTheme,
  colors: {
    ...DefaultTheme.colors,
    background: '#0A0A0A',
    card: '#0A0A0A',
    text: '#FFFFFF',
    primary: '#6C63FF',
    border: '#1A1A1A',
  },
};

export default function App(): React.JSX.Element {
  useEffect(() => {
    void preloadAllModels();
  }, []);

  return (
    <SafeAreaProvider>
      <NavigationContainer theme={navTheme}>
        <StatusBar barStyle="light-content" backgroundColor="#0A0A0A" />
        <Stack.Navigator
        screenOptions={{
          headerStyle: { backgroundColor: '#0A0A0A' },
          headerTintColor: '#FFFFFF',
          headerTitleStyle: { fontWeight: '700' },
          contentStyle: { backgroundColor: '#0A0A0A' },
        }}
      >
        <Stack.Screen
          name="Home"
          component={HomeScreen}
          options={{ title: 'Liveness Kit' }}
        />
        <Stack.Screen
          name="Liveness"
          component={LivenessScreen}
          options={{ title: 'Liveness Detection' }}
        />
        <Stack.Screen
          name="Gesture"
          component={GestureScreen}
          options={{ title: 'Gesture Verification' }}
        />
        <Stack.Screen
          name="Age"
          component={AgeScreen}
          options={{ title: 'Age Estimation' }}
        />
        </Stack.Navigator>
      </NavigationContainer>
    </SafeAreaProvider>
  );
}
