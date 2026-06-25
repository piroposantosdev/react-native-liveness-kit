import { useEffect, useRef, useState } from 'react';
import { Image, Platform } from 'react-native';
import RNFS from 'react-native-fs';
import { InferenceSession } from 'onnxruntime-react-native';

/* -------------------------------------------------------------------------- */
/*                        In-memory session cache                             */
/* -------------------------------------------------------------------------- */

// Keyed by the static asset module id returned by `require('....onnx')`.
const sessionCache = new Map<number, InferenceSession>();
// De-duplicates concurrent loads of the same module so two components mounting
// at once don't each create a session.
const inflightLoads = new Map<number, Promise<InferenceSession>>();

export interface UseModelSessionResult {
  session: InferenceSession | null;
  isLoading: boolean;
  error: Error | null;
}

function stripScheme(path: string): string {
  return path.startsWith('file://') ? path.replace('file://', '') : path;
}

/**
 * Resolves a bundled `.onnx` asset (required via `require()` and bundled by
 * Metro because the consumer added `'onnx'` to `resolver.assetExts`) to a
 * real filesystem path that `InferenceSession.create` can open.
 *
 * Pure React Native CLI — no Expo. Uses `Image.resolveAssetSource` (which works
 * for any Metro asset, not just images) and `react-native-fs` to materialize
 * the bytes into the cache directory:
 *
 *   - **Dev** (Metro running): the asset URI is an `http(s)://` URL served by
 *     Metro → download it.
 *   - **Release iOS**: the URI is a `file://` path inside the app bundle → use
 *     it directly.
 *   - **Release Android**: the asset lives inside the APK under `assets/` →
 *     copy it out with `copyFileAssets`.
 */
async function resolveAssetToFilePath(moduleId: number): Promise<string> {
  const source = Image.resolveAssetSource(moduleId);
  if (!source || !source.uri) {
    throw new Error('useModelSession: could not resolve the .onnx asset source');
  }

  const uri = source.uri;

  // Extract the model filename from the URI (e.g. "gender.onnx") so the cache
  // key includes the actual model name. Without this, release builds only have
  // the numeric moduleId as a key — and moduleIds shift between builds, causing
  // stale entries for one model to be silently reused as a different model
  // (e.g. face_landmarks.onnx [192×192] loaded where gender.onnx [96×96] is
  // expected → "Got: 96 Expected: 192" at inference time).
  const rawFilename = uri.split('/').pop() ?? '';
  const filename = (rawFilename.split('?')[0] || `module-${moduleId}`).replace(
    /[^a-zA-Z0-9._-]/g,
    '_',
  );

  // In dev (Metro), the URL carries a `?hash=<hex>` that changes with file
  // content, giving strong cache-busting. In release there is no hash, so the
  // filename alone is the discriminator (models are immutable in a given build).
  const hashMatch = uri.match(/[?&]hash=([a-f0-9]+)/i);
  const tag = hashMatch ? (hashMatch[1] as string) : String(moduleId);
  const dest = `${RNFS.CachesDirectoryPath}/lk-${filename}-${tag}`;

  // ALWAYS re-materialize the asset, overwriting any copy a previous run/build
  // left behind. The cache key (`tag`) can collide across builds — in dev when
  // Metro reuses a `?hash=`, in release when the numeric moduleId repeats — and
  // reusing a stale file silently loads the WRONG model bytes (e.g. a 192×192
  // NCHW model where a 256×256 NHWC one is expected → "invalid dimensions for
  // input" at inference). The in-memory `sessionCache` dedupes within a launch,
  // so this copy/download runs at most once per model per launch.
  await RNFS.unlink(dest).catch(() => {});

  if (uri.startsWith('http://') || uri.startsWith('https://')) {
    // Development: Metro serves the current bytes for this asset path.
    const { promise } = RNFS.downloadFile({ fromUrl: uri, toFile: dest });
    const res = await promise;
    if (res.statusCode && res.statusCode >= 400) {
      throw new Error(`useModelSession: failed to download model (HTTP ${res.statusCode})`);
    }
    return dest;
  }

  if (uri.startsWith('file://')) {
    // Release iOS (or any plain file URI): copy into cache for a stable path.
    await RNFS.copyFile(stripScheme(uri), dest);
    return dest;
  }

  if (Platform.OS === 'android') {
    // Release Android: the asset is packaged inside the APK. `uri` is the
    // asset-relative name; copy it out so ORT can open a real file.
    const assetName = uri.replace(/^asset:\/+/, '');
    await RNFS.copyFileAssets(assetName, dest);
    return dest;
  }

  // Fallback: assume it is already a usable path.
  return stripScheme(uri);
}

async function loadSession(moduleId: number): Promise<InferenceSession> {
  const cached = sessionCache.get(moduleId);
  if (cached) {
    return cached;
  }
  const inflight = inflightLoads.get(moduleId);
  if (inflight) {
    return inflight;
  }

  const promise = (async (): Promise<InferenceSession> => {
    const path = await resolveAssetToFilePath(moduleId);
    // CPU-only: CoreML can fail at *inference* time (lazy compilation on the
    // first session.run() call) in ways our load-time try/catch cannot catch,
    // producing opaque non-Error rejections. CPU is reliable everywhere and
    // fast enough for all models in this package.
    const session = await InferenceSession.create(path, {
      executionProviders: ['cpu'],
      graphOptimizationLevel: 'all',
    });
    sessionCache.set(moduleId, session);
    return session;
  })();

  inflightLoads.set(moduleId, promise);
  try {
    return await promise;
  } finally {
    inflightLoads.delete(moduleId);
  }
}

/**
 * Lazily loads (and memoizes for the lifetime of the app) an ONNX
 * `InferenceSession` from a statically-required `.onnx` asset.
 *
 * @param moduleId the value of `require('../models/x.onnx')`.
 */
export function useModelSession(moduleId: number): UseModelSessionResult {
  const [session, setSession] = useState<InferenceSession | null>(
    () => sessionCache.get(moduleId) ?? null,
  );
  const [isLoading, setIsLoading] = useState<boolean>(!sessionCache.has(moduleId));
  const [error, setError] = useState<Error | null>(null);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;

    const existing = sessionCache.get(moduleId);
    if (existing) {
      setSession(existing);
      setIsLoading(false);
      setError(null);
      return () => {
        mountedRef.current = false;
      };
    }

    setIsLoading(true);
    setError(null);

    loadSession(moduleId)
      .then((s) => {
        if (mountedRef.current) {
          setSession(s);
          setIsLoading(false);
        }
      })
      .catch((e: unknown) => {
        if (mountedRef.current) {
          setError(e instanceof Error ? e : new Error(String(e)));
          setIsLoading(false);
        }
      });

    return () => {
      mountedRef.current = false;
    };
  }, [moduleId]);

  return { session, isLoading, error };
}

/**
 * Imperative loader for non-component contexts (e.g. preloading). Shares the
 * same cache as the hook.
 */
export function preloadModelSession(moduleId: number): Promise<InferenceSession> {
  return loadSession(moduleId);
}

/** Clears the in-memory cache (mainly for tests). */
export function clearModelSessionCache(): void {
  sessionCache.clear();
  inflightLoads.clear();
}
