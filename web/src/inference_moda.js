import * as ort from 'onnxruntime-web';
import {
  MODA_DIMENSIONS,
  MODA_IMAGE_SIZE,
  MODA_MODEL_KEY,
  MODA_MODEL_REVISION,
  MODA_PREPROCESSING_KEY,
  normalizeModaVector,
  resizeRgbaToModaTensorData,
  validateModaManifest,
} from './moda_contract.mjs';

const MODEL_CACHE = 'tvs-models-v2.0.1';
const MODEL_PATH = '/static/models/moda/moda-fashion-512d.onnx';
const MANIFEST_PATH = MODEL_PATH + '.manifest.json';
let sessionPromise = null;

function cacheRequest(path) {
  return new Request(new URL(path, globalThis.location.origin), { method: 'GET' });
}

async function modelCache() {
  if (!globalThis.caches) throw new Error('Cache Storage is unavailable in this browser.');
  return caches.open(MODEL_CACHE);
}

async function sha256Hex(buffer) {
  if (!globalThis.crypto?.subtle) throw new Error('Secure SHA-256 verification requires HTTPS.');
  const digest = await crypto.subtle.digest('SHA-256', buffer);
  return Array.from(new Uint8Array(digest), (value) => value.toString(16).padStart(2, '0')).join('');
}

async function readCachedBundle() {
  const cache = await modelCache();
  const [modelResponse, manifestResponse] = await Promise.all([
    cache.match(cacheRequest(MODEL_PATH)),
    cache.match(cacheRequest(MANIFEST_PATH)),
  ]);
  if (!modelResponse || !manifestResponse) {
    throw new Error('MODA has not been imported on this device. Import the ONNX file and its manifest on the laptop.');
  }
  const manifest = await manifestResponse.json();
  const modelBytes = await modelResponse.arrayBuffer();
  validateModaManifest(manifest, manifest.onnx_file, modelBytes.byteLength);
  const actualHash = await sha256Hex(modelBytes);
  if (actualHash.toLowerCase() !== manifest.onnx_sha256.toLowerCase()) {
    throw new Error('MODA ONNX SHA-256 mismatch. Re-import the model bundle.');
  }
  return { modelBytes, manifest };
}

function executionProviders() {
  return globalThis.navigator?.gpu ? ['webgpu', 'wasm'] : ['wasm'];
}

async function getSession() {
  if (!sessionPromise) {
    sessionPromise = (async () => {
      const { modelBytes } = await readCachedBundle();
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.wasmPaths = '/static/ort/';
      let lastError;
      for (const provider of executionProviders()) {
        try {
          const session = await ort.InferenceSession.create(new Uint8Array(modelBytes), {
            executionProviders: [provider],
            graphOptimizationLevel: 'all',
            enableCpuMemArena: true,
            enableMemPattern: true,
          });
          if (session.inputNames.length !== 1 || session.inputNames[0] !== 'pixel_values') {
            session.release();
            throw new Error('Unexpected MODA input names: ' + session.inputNames.join(', '));
          }
          if (session.outputNames.length !== 1 || session.outputNames[0] !== 'image_embeds') {
            session.release();
            throw new Error('Unexpected MODA output names: ' + session.outputNames.join(', '));
          }
          return session;
        } catch (error) {
          lastError = error;
        }
      }
      throw new Error('Could not initialize the local MODA ONNX model: ' + (lastError?.message || 'unknown error'));
    })();
  }
  try {
    return await sessionPromise;
  } catch (error) {
    sessionPromise = null;
    throw error;
  }
}

export async function hasModaBundle() {
  try {
    const cache = await modelCache();
    const [modelResponse, manifestResponse] = await Promise.all([
      cache.match(cacheRequest(MODEL_PATH)),
      cache.match(cacheRequest(MANIFEST_PATH)),
    ]);
    if (!modelResponse || !manifestResponse) return false;
    const manifest = await manifestResponse.json();
    validateModaManifest(
      manifest,
      manifest.onnx_file,
      Number(modelResponse.headers.get('content-length') || manifest.onnx_bytes),
    );
    return true;
  } catch {
    return false;
  }
}

export async function importModaBundle(fileList) {
  const files = Array.from(fileList || []);
  const onnxFile = files.find((file) => file.name.toLowerCase().endsWith('.onnx'));
  const manifestFile = files.find((file) => file.name.toLowerCase().endsWith('.onnx.manifest.json'));
  if (!onnxFile || !manifestFile) {
    throw new Error('Select both the MODA .onnx file and its matching .onnx.manifest.json file.');
  }
  if (!onnxFile.size || onnxFile.size > 1500 * 1024 * 1024) {
    throw new Error('The MODA ONNX file is empty or exceeds the 1.5GB import limit.');
  }
  const manifest = JSON.parse(await manifestFile.text());
  validateModaManifest(manifest, onnxFile.name, onnxFile.size);
  const buffer = await onnxFile.arrayBuffer();
  const actualHash = await sha256Hex(buffer);
  if (actualHash.toLowerCase() !== manifest.onnx_sha256.toLowerCase()) {
    throw new Error('The selected ONNX file does not match the manifest SHA-256.');
  }
  const estimate = await navigator.storage?.estimate?.();
  if (estimate?.quota && estimate.usage !== undefined) {
    const free = estimate.quota - estimate.usage;
    if (free < onnxFile.size * 1.15) {
      throw new Error('Insufficient browser storage for MODA. Free space: ' + (free / 1024 / 1024).toFixed(0) + 'MB.');
    }
  }
  const cache = await modelCache();
  await cache.put(
    cacheRequest(MODEL_PATH),
    new Response(onnxFile, { headers: { 'Content-Type': 'application/octet-stream', 'Content-Length': String(onnxFile.size) } }),
  );
  await cache.put(
    cacheRequest(MANIFEST_PATH),
    new Response(manifestFile, { headers: { 'Content-Type': 'application/json', 'Content-Length': String(manifestFile.size) } }),
  );
  sessionPromise = null;
  try {
    await getSession();
  } catch (error) {
    await Promise.all([
      cache.delete(cacheRequest(MODEL_PATH)),
      cache.delete(cacheRequest(MANIFEST_PATH)),
    ]);
    sessionPromise = null;
    throw error;
  }
  return {
    model_key: MODA_MODEL_KEY,
    model_revision: MODA_MODEL_REVISION,
    preprocessing_key: MODA_PREPROCESSING_KEY,
    bytes: onnxFile.size,
  };
}

async function imageToTensor(blob) {
  const bitmap = await createImageBitmap(blob, { imageOrientation: 'from-image' });
  try {
    if (!bitmap.width || !bitmap.height || bitmap.width * bitmap.height > 40_000_000) {
      throw new Error('MODA supports images up to 40 megapixels.');
    }
    const canvas = document.createElement('canvas');
    canvas.width = bitmap.width;
    canvas.height = bitmap.height;
    const context = canvas.getContext('2d', { willReadFrequently: true });
    if (!context) throw new Error('Canvas 2D context is unavailable.');
    // Keep source pixels intact; resize with the same separable bicubic filter used by Pillow/OpenCLIP.
    context.drawImage(bitmap, 0, 0);
    const rgba = context.getImageData(0, 0, bitmap.width, bitmap.height).data;
    const data = resizeRgbaToModaTensorData(rgba, bitmap.width, bitmap.height);
    return new ort.Tensor('float32', data, [1, 3, MODA_IMAGE_SIZE, MODA_IMAGE_SIZE]);
  } finally {
    bitmap.close?.();
  }
}

export async function embedModaImage(blob) {
  const session = await getSession();
  const tensor = await imageToTensor(blob);
  const outputs = await session.run({ pixel_values: tensor });
  const output = outputs.image_embeds;
  if (!output?.data || output.data.length !== MODA_DIMENSIONS) {
    throw new Error('MODA output must contain ' + MODA_DIMENSIONS + ' values.');
  }
  return {
    model_key: MODA_MODEL_KEY,
    model_revision: MODA_MODEL_REVISION,
    preprocessing_key: MODA_PREPROCESSING_KEY,
    embedding_kind: 'global',
    crop_index: -1,
    crop_label: null,
    is_l2_normalized: true,
    vector: normalizeModaVector(output.data),
  };
}

export async function checkModaModel() {
  try {
    await getSession();
    return true;
  } catch {
    return false;
  }
}

export async function releaseModaModel() {
  if (sessionPromise) {
    try { (await sessionPromise).release(); } catch { /* ignore release failures */ }
  }
  sessionPromise = null;
}
