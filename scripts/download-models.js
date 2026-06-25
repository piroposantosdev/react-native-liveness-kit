#!/usr/bin/env node
/* eslint-disable no-console */
/**
 * download-models.js
 * ------------------------------------------------------------------
 * MAINTAINER-ONLY script. Consumers of react-native-liveness-kit do
 * NOT run this — the .onnx files are already committed to `models/`
 * and shipped inside the npm tarball.
 *
 * Run once before publishing a new model set:
 *
 *     node scripts/download-models.js
 *
 * For each model we either (a) download a ready-made ONNX directly, or
 * (b) print the exact conversion command when only a PyTorch/TF source
 * exists. Conversion steps that need Python tooling are intentionally
 * NOT executed automatically — they are documented and must be run by a
 * maintainer with the right environment, then the resulting .onnx
 * dropped into `models/`.
 *
 * Network downloads use Node's built-in https only — no extra deps.
 * ------------------------------------------------------------------
 */

const fs = require('fs');
const path = require('path');
const https = require('https');
const { spawnSync } = require('child_process');

const MODELS_DIR = path.resolve(__dirname, '..', 'models');

/**
 * Each entry documents origin, target size, and how to obtain it.
 *
 * `url`        — direct ONNX download (used when available).
 * `convert`    — human instructions printed when no direct URL exists.
 * `maxBytes`   — soft size budget; a warning is printed if exceeded.
 */
const MODELS = [
  {
    file: 'face_detector.onnx',
    maxBytes: 13 * 1024 * 1024,
    origin:
      'YOLOv8n-face, pre-converted ONNX from deepghs/yolo-face on Hugging Face. ' +
      'Input [1,3,640,640] 0-1, YOLOv8 output [1,C,8400].',
    url: 'https://huggingface.co/deepghs/yolo-face/resolve/main/yolov8n-face/model.onnx',
    convert: [
      'pip install ultralytics',
      'yolo export model=yolov8n-face.pt format=onnx imgsz=640 opset=12',
      '# then: mv yolov8n-face.onnx models/face_detector.onnx',
    ],
  },
  {
    file: 'age.onnx',
    maxBytes: 90 * 1024 * 1024,
    origin:
      'FairFace age (ViT, int8-quantized ≈ 83 MB) from ' +
      'onnx-community/fairface_age_image_detection-ONNX. Input [1,3,224,224] ' +
      'RGB normalized to [-1,1], output [1,9] age-bucket logits. Bucket ' +
      'classification is stable across crops/angles (unlike small regressors).',
    url:
      'https://huggingface.co/onnx-community/fairface_age_image_detection-ONNX/resolve/main/onnx/model_quantized.onnx',
    convert: [
      '# Pre-converted ONNX of dima806/fairface_age_image_detection (ViT).',
    ],
  },
  {
    file: 'face_embedding.onnx',
    maxBytes: 15 * 1024 * 1024,
    origin:
      'InsightFace buffalo_s ArcFace (MobileFaceNet w600k_mbf), mirrored by ' +
      'immich-app. Input [1,3,112,112] normalized (x-0.5)/0.5, output 512-D.',
    url:
      'https://huggingface.co/immich-app/buffalo_s/resolve/main/recognition/model.onnx',
    convert: [
      '# buffalo_l uses w600k_r50 (174 MB) — too large to bundle. buffalo_s',
      '# uses the ~13 MB MobileFaceNet variant used here.',
    ],
  },
  {
    file: 'liveness_1.onnx',
    maxBytes: 2 * 1024 * 1024,
    origin:
      'MiniFASNetV2 (scale 2.7, 80x80) anti-spoofing from ' +
      'minivision-ai/Silent-Face-Anti-Spoofing. Input [1,3,80,80] -> [1,3] ' +
      '(spoof / real / undefined).',
    url: null,
    convert: [
      '# No public ONNX — generate from the pretrained PyTorch weights:',
      'python3.12 -m venv venv-torch && ./venv-torch/bin/pip install "numpy<2" torch onnx',
      './venv-torch/bin/python scripts/generate_liveness.py',
      '# (writes BOTH liveness_1.onnx and liveness_2.onnx into models/)',
    ],
  },
  {
    file: 'liveness_2.onnx',
    maxBytes: 2 * 1024 * 1024,
    origin:
      'MiniFASNetV1SE (scale 4.0, 80x80) anti-spoofing from ' +
      'minivision-ai/Silent-Face-Anti-Spoofing. Input [1,3,80,80] -> [1,3].',
    url: null,
    convert: [
      '# Produced together with liveness_1.onnx by:',
      './venv-torch/bin/python scripts/generate_liveness.py',
    ],
  },
  {
    file: 'gender.onnx',
    maxBytes: 2 * 1024 * 1024,
    origin:
      'InsightFace buffalo_l genderage.onnx (public-data/insightface). ' +
      'Input [1,3,96,96] float32 raw 0-255 RGB. ' +
      'Output [1,3] = [female_logit, male_logit, age]. Only the gender head is used; ' +
      'FairFace handles age. Gender direction verified empirically: index 1 = male.',
    url:
      'https://huggingface.co/public-data/insightface/resolve/main/models/buffalo_l/genderage.onnx',
    convert: [
      '# Part of the InsightFace buffalo_l model pack (pip install insightface).',
    ],
  },
  {
    file: 'face_landmarks.onnx',
    maxBytes: 6 * 1024 * 1024,
    origin:
      'MediaPipe Face Mesh V2 "WITH ATTENTION" (FaceLandmarker), the model bundled ' +
      'in Google\'s face_landmarker.task, converted tflite→ONNX via tf2onnx. ' +
      'Input [1,256,256,3] RGB 0-1 (NHWC). Outputs a [1,1,1,1434] landmark tensor ' +
      '(478 x,y,z in 256-crop pixels) + presence score. The attention sub-models ' +
      'refine eyes/lips/iris at high resolution, so eyelid points converge on blink ' +
      'and lip points separate on jaw-open (the base 468 mesh did NOT — its coarse ' +
      'eyelids made EAR/blink impossible).',
    // The asset is a .task (zip) of .tflite models; conversion needs tf2onnx +
    // tensorflow (Python ≤3.12). A script does the whole thing.
    url: null,
    convert: [
      '# No public ONNX — generate it (downloads the .task and converts tflite→ONNX):',
      'python3.12 -m venv venv-tf && ./venv-tf/bin/pip install tensorflow tf2onnx "onnx==1.16.2"',
      './venv-tf/bin/python scripts/generate_face_landmarks.py',
    ],
  },
];

function ensureDir(dir) {
  if (!fs.existsSync(dir)) {
    fs.mkdirSync(dir, { recursive: true });
  }
}

function download(url, dest, redirectsLeft = 5) {
  return new Promise((resolve, reject) => {
    const req = https.get(url, { headers: { 'User-Agent': 'liveness-kit-dl' } }, (res) => {
      if (
        res.statusCode &&
        res.statusCode >= 300 &&
        res.statusCode < 400 &&
        res.headers.location
      ) {
        res.resume();
        if (redirectsLeft <= 0) {
          reject(new Error('Too many redirects'));
          return;
        }
        resolve(download(res.headers.location, dest, redirectsLeft - 1));
        return;
      }
      if (res.statusCode !== 200) {
        res.resume();
        reject(new Error(`HTTP ${res.statusCode} for ${url}`));
        return;
      }
      const tmp = `${dest}.part`;
      const out = fs.createWriteStream(tmp);
      res.pipe(out);
      out.on('finish', () => out.close(() => {
        fs.renameSync(tmp, dest);
        resolve();
      }));
      out.on('error', reject);
    });
    req.on('error', reject);
  });
}

function printConvert(model) {
  console.log(`\n  ↳ No direct download configured for ${model.file}.`);
  console.log('    Origin:', model.origin);
  console.log('    Conversion steps:');
  for (const line of model.convert) {
    console.log('      ', line);
  }
  console.log(`    Then place the result at: models/${model.file}`);
}

async function main() {
  ensureDir(MODELS_DIR);
  console.log(`Target directory: ${MODELS_DIR}\n`);

  let ok = 0;
  let manual = 0;
  let failed = 0;

  for (const model of MODELS) {
    const dest = path.join(MODELS_DIR, model.file);
    if (fs.existsSync(dest) && fs.statSync(dest).size > 0) {
      console.log(`✓ ${model.file} already present (${fs.statSync(dest).size} bytes) — skipping`);
      ok += 1;
      continue;
    }

    if (!model.url && model.generate) {
      process.stdout.write(`⚙ Generating ${model.file} via ${model.generate} ... `);
      const script = path.join(__dirname, model.generate);
      const res = spawnSync('python3', [script], { encoding: 'utf8' });
      if (res.status === 0 && fs.existsSync(dest) && fs.statSync(dest).size > 0) {
        console.log(`done (${fs.statSync(dest).size} bytes, STUB)`);
        ok += 1;
      } else {
        console.log('FAILED');
        if (res.stderr) {
          console.error(res.stderr.trim());
        }
        console.error('  Install onnx: pip3 install --break-system-packages onnx');
        printConvert(model);
        failed += 1;
      }
      continue;
    }

    if (!model.url) {
      console.log(`• ${model.file}: requires manual conversion`);
      printConvert(model);
      manual += 1;
      continue;
    }

    process.stdout.write(`↓ Downloading ${model.file} ... `);
    try {
      await download(model.url, dest);
      const size = fs.statSync(dest).size;
      console.log(`done (${size} bytes)`);
      if (size > model.maxBytes) {
        console.warn(
          `  ⚠ ${model.file} is ${size} bytes, over the ${model.maxBytes}-byte budget. ` +
            'Consider quantizing.',
        );
      }
      ok += 1;
    } catch (err) {
      console.log('FAILED');
      console.error(`  ${err.message}`);
      printConvert(model);
      failed += 1;
    }
  }

  console.log(`\nSummary: ${ok} ready, ${manual} need manual conversion, ${failed} failed.`);
  console.log(
    'All six files must exist in models/ before `npm publish`. ' +
      'They are bundled into the package (see .npmignore).',
  );
  if (failed > 0) {
    process.exitCode = 1;
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
