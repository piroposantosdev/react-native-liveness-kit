module.exports = {
  presets: ['module:@react-native/babel-preset'],
  // Required for react-native-vision-camera frame processors (worklets).
  plugins: ['react-native-worklets-core/plugin'],
};
