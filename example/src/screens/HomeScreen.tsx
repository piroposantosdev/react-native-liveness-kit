import { CalendarDays, Fingerprint, ScanFace, type LucideIcon } from 'lucide-react-native';
import React from 'react';
import {
  Linking,
  ScrollView,
  StyleSheet,
  Text,
  TouchableOpacity,
  View,
} from 'react-native';
import type { NativeStackScreenProps } from '@react-navigation/native-stack';

import type { RootStackParamList } from '../App';

type Props = NativeStackScreenProps<RootStackParamList, 'Home'>;

interface CardData {
  icon: LucideIcon;
  iconColor: string;
  iconBg: string;
  title: string;
  description: string;
  route: keyof RootStackParamList;
}

const CARDS: CardData[] = [
  {
    icon: ScanFace,
    iconColor: '#6C63FF',
    iconBg: 'rgba(108,99,255,0.12)',
    title: 'Liveness Detection',
    description: 'Detecta se a pessoa é real ou fraude',
    route: 'Liveness',
  },
  {
    icon: Fingerprint,
    iconColor: '#34D399',
    iconBg: 'rgba(52,211,153,0.12)',
    title: 'Gesture Verification',
    description: 'Confirma identidade + gestos',
    route: 'Gesture',
  },
  {
    icon: CalendarDays,
    iconColor: '#60A5FA',
    iconBg: 'rgba(96,165,250,0.12)',
    title: 'Age Estimation',
    description: 'Estima a faixa etária da pessoa',
    route: 'Age',
  },
];

export function HomeScreen({ navigation }: Props): React.JSX.Element {
  return (
    <View style={styles.container}>
      <ScrollView contentContainerStyle={styles.content}>
        <Text style={styles.title}>Liveness Kit</Text>
        <Text style={styles.subtitle}>
          On-device face analysis · No backend · No download
        </Text>

        <View style={styles.cards}>
          {CARDS.map((card) => (
            <TouchableOpacity
              key={card.route}
              style={styles.card}
              activeOpacity={0.75}
              onPress={() => navigation.navigate(card.route)}
            >
              <View style={[styles.cardIconWrap, { backgroundColor: card.iconBg }]}>
                {React.createElement(card.icon, {
                  size: 26,
                  color: card.iconColor,
                  strokeWidth: 1.6,
                })}
              </View>
              <View style={styles.cardText}>
                <Text style={styles.cardTitle}>{card.title}</Text>
                <Text style={styles.cardDescription}>{card.description}</Text>
              </View>
            </TouchableOpacity>
          ))}
        </View>
      </ScrollView>

      <View style={styles.footerRow}>
        <Text style={styles.footerText}>Powered by </Text>
        <TouchableOpacity
          onPress={() => {
            void Linking.openURL('https://github.com/piroposantosdev');
          }}
          hitSlop={{ top: 8, bottom: 8, left: 4, right: 4 }}
          activeOpacity={0.6}
        >
          <Text style={[styles.footerText, styles.footerLink]}>PiropoSantosDev</Text>
        </TouchableOpacity>
        <Text style={styles.footerText}> · React Native</Text>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: '#0A0A0A' },
  content: { padding: 24, paddingTop: 16 },
  title: { color: '#FFFFFF', fontSize: 32, fontWeight: '700' },
  subtitle: { color: '#888888', fontSize: 14, marginTop: 6, marginBottom: 28 },
  cards: { gap: 14 },
  card: {
    flexDirection: 'row',
    alignItems: 'center',
    backgroundColor: '#111111',
    borderRadius: 18,
    padding: 18,
    borderWidth: 1,
    borderColor: '#1E1E1E',
  },
  cardIconWrap: {
    width: 52,
    height: 52,
    borderRadius: 14,
    justifyContent: 'center',
    alignItems: 'center',
    marginRight: 16,
  },
  cardText: { flex: 1 },
  cardTitle: { color: '#FFFFFF', fontSize: 17, fontWeight: '700' },
  cardDescription: { color: '#666666', fontSize: 13, marginTop: 3 },
  footerRow: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    justifyContent: 'center',
    alignItems: 'center',
    paddingVertical: 16,
    marginBottom: 30,
  },
  footerText: {
    color: '#333333',
    fontSize: 12,
  },
  footerLink: {
    color: '#6C63FF',
    fontWeight: '600',
  },
});
