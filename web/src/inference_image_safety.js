import { createOnnxSession, getOnnxRuntimeStatus } from './webgpu_runtime.mjs';
import {
  SAFETY_INPUT_SIZE,
  SAFETY_LABELS,
  SAFETY_MODEL_BYTES,
  SAFETY_MODEL_KEY,
  SAFETY_MODEL_REVISION,
  SAFETY_MODEL_SHA256,
  SAFETY_MODEL_URL,
  validateSafetyProbabilities,
} from './safety_contract.mjs';

const MODEL_CACHE = 'tvs-models-v2.0.1';
const MODEL_PATH = '/static/models/safety/owen-image-safety-s.onnx';
let sessionPromise = null;
let modelBytesPromise = null;

function cacheRequest() {
  return new Request(new URL(MODEL_PATH, globalThis.location.origin), { method: 'GET' });
}

async function cacheStore() {
  if (!globalThis.caches) throw new Error('Cache Storage is unavailable in this browser.');
  return caches.open(MODEL_CACHE);
}

async function sha256Hex(buffer) {
  if (!globalThis.crypto?.subtle) throw new Error('Secure SHA-256 verification requires HTTPS.');
  const digest = await crypto.subtle.digest('SHA-256', buffer);
  return Array.from(new Uint8Array(digest), (value) => value.toString(16).padStart(2, '0')).join('');
}

async function readModelBytes() {
  if (!modelBytesPromise) {
    modelBytesPromise = (async () => {
      const cache = await cacheStore();
      const request = cacheRequest();
      let response = await cache.match(request);
      if (!response) {
        response = await fetch(SAFETY_MODEL_URL, {
          method: 'GET',
          mode: 'cors',
          credentials: 'omit',
          cache: 'no-store',
        });
        if (!response.ok) throw new Error('Could not download image-safety ONNX model: HTTP ' + response.status);
        const buffer = await response.arrayBuffer();
        if (buffer.byteLength !== SAFETY_MODEL_BYTES) {
          throw new Error('Image-safety model size mismatch. Expected ' + SAFETY_MODEL_BYTES + ' bytes.');
        }
        const digest = await sha256Hex(buffer);
        if (digest.toLowerCase() !== SAFETY_MODEL_SHA256) {
          throw new Error('Image-safety model SHA-256 mismatch.');
        }
        response = new Response(buffer, {
          headers: {
            'Content-Type': 'application/octet-stream',
            'Content-Length': String(buffer.byteLength),
          },
        });
        await cache.put(request, response.clone());
      }
      const buffer = await response.arrayBuffer();
      if (buffer.byteLength !== SAFETY_MODEL_BYTES) throw new Error('Cached image-safety model has an invalid size.');
      const digest = await sha256Hex(buffer);
      if (digest.toLowerCase() !== SAFETY_MODEL_SHA256) {
        await cache.delete(request);
        throw new Error('Cached image-safety model SHA-256 mismatch. Download it again.');
      }
      return buffer;
    })();
  }
  try {
    return await modelBytesPromise;
  } catch (error) {
    modelBytesPromise = null;
    throw error;
  }
}

async function getSession(options = {}) {
  if (!sessionPromise) {
    sessionPromise = (async () => {
      const bytes = await readModelBytes();
      const runtime = await createOnnxSession('ImageSafety', new Uint8Array(bytes), {
        requireWebGPU: options.requireWebGPU === true,
        graphOptimizationLevel: 'all',
        enableCpuMemArena: true,
        enableMemPattern: true,
      });
      const { session } = runtime;
      if (session.inputNames.length !== 1 || session.inputNames[0] !== 'image') {
        session.release();
        throw new Error('Unexpected image-safety ONNX input: ' + session.inputNames.join(', '));
      }
      if (session.outputNames.length !== 1) {
        session.release();
        throw new Error('Unexpected image-safety ONNX outputs: ' + session.outputNames.join(', '));
      }
      return runtime;
    })();
  }
  try {
    let runtime = await sessionPromise;
    if (options.requireWebGPU && runtime.provider !== 'webgpu') {
      runtime.session.release();
      sessionPromise = null;
      return getSession(options);
    }
    return runtime;
  } catch (error) {
    sessionPromise = null;
    throw error;
  }
}

export function getImageSafetyRuntimeStatus() {
  return getOnnxRuntimeStatus('ImageSafety');
}

export async function hasImageSafetyBundle() {
  try {
    const cache = await cacheStore();
    const response = await cache.match(cacheRequest());
    if (!response) return false;
    const buffer = await response.arrayBuffer();
    return buffer.byteLength === SAFETY_MODEL_BYTES
      && (await sha256Hex(buffer)).toLowerCase() === SAFETY_MODEL_SHA256;
  } catch {
    return false;
  }
}

export async function loadImageSafetyModel() {
  await getSession();
  return {
    model_key: SAFETY_MODEL_KEY,
    model_revision: SAFETY_MODEL_REVISION,
    bytes: SAFETY_MODEL_BYTES,
  };
}

export async function checkImageSafetyModel() {
  try {
    await getSession();
    return true;
  } catch {
    return false;
  }
}

async function imageToTensor(blob, ort) {
  const bitmap = await createImageBitmap(blob, { imageOrientation: 'from-image' });
  try {
    if (!bitmap.width || !bitmap.height || bitmap.width * bitmap.height > 40_000_000) {
      throw new Error('Image-safety model supports images up to 40 megapixels.');
    }
    const canvas = document.createElement('canvas');
    canvas.width = SAFETY_INPUT_SIZE;
    canvas.height = SAFETY_INPUT_SIZE;
    const context = canvas.getContext('2d', { willReadFrequently: true });
    if (!context) throw new Error('Canvas 2D context is unavailable.');
    context.imageSmoothingEnabled = true;
    context.imageSmoothingQuality = 'low';
    context.drawImage(bitmap, 0, 0, SAFETY_INPUT_SIZE, SAFETY_INPUT_SIZE);
    const rgba = context.getImageData(0, 0, SAFETY_INPUT_SIZE, SAFETY_INPUT_SIZE).data;
    const plane = SAFETY_INPUT_SIZE * SAFETY_INPUT_SIZE;
    const chw = new Float32Array(3 * plane);
    for (let pixel = 0; pixel < plane; pixel += 1) {
      const offset = pixel * 4;
      chw[pixel] = rgba[offset];
      chw[plane + pixel] = rgba[offset + 1];
      chw[2 * plane + pixel] = rgba[offset + 2];
    }
    return new ort.Tensor('float32', chw, [1, 3, SAFETY_INPUT_SIZE, SAFETY_INPUT_SIZE]);
  } finally {
    bitmap.close?.();
  }
}

export async function analyzeImageSafety(blob, options = {}) {
  const runtime = await getSession(options);
  const { session, ort } = runtime;
  const input = await imageToTensor(blob, ort);
  const outputName = session.outputNames[0];
  const results = await session.run({ image: input });
  const output = results[outputName];
  if (!output?.data || output.data.length !== SAFETY_LABELS.length) {
    throw new Error('Image-safety ONNX output must contain three scores.');
  }
  const analysis = validateSafetyProbabilities(output.data);
  return {
    ...analysis,
    model_key: SAFETY_MODEL_KEY,
    model_revision: SAFETY_MODEL_REVISION,
    model_license: 'MIT',
    source: 'OwenElliott/image-safety-classifier-s',
    execution_provider: runtime.provider,
  };
}

export async function releaseImageSafetyModel() {
  if (sessionPromise) {
    try { (await sessionPromise).session.release(); } catch { /* ignore release failures */ }
  }
  sessionPromise = null;
  modelBytesPromise = null;
}
