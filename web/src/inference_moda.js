import { createOnnxSession, getOnnxRuntimeStatus } from './webgpu_runtime.mjs';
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
export const MODA_MODEL_ASSET_URL = MODEL_PATH;
export const MODA_MANIFEST_ASSET_URL = MANIFEST_PATH;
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

async function getSession(options = {}) {
  if (!sessionPromise) {
    sessionPromise = (async () => {
      const { modelBytes } = await readCachedBundle();
      const runtime = await createOnnxSession('MODA', new Uint8Array(modelBytes), {
        requireWebGPU: options.requireWebGPU === true,
        graphOptimizationLevel: 'all',
        enableCpuMemArena: true,
        enableMemPattern: true,
      });
      const { session } = runtime;
      if (session.inputNames.length !== 1 || session.inputNames[0] !== 'pixel_values') {
        session.release();
        throw new Error('Unexpected MODA input names: ' + session.inputNames.join(', '));
      }
      if (session.outputNames.length !== 1 || session.outputNames[0] !== 'image_embeds') {
        session.release();
        throw new Error('Unexpected MODA output names: ' + session.outputNames.join(', '));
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

export function getModaRuntimeStatus() {
  return getOnnxRuntimeStatus('MODA');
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

async function persistVerifiedModaBundle({ fileName, buffer, manifest }) {
  const modelBytes = buffer instanceof ArrayBuffer ? buffer : buffer.buffer;
  const byteLength = modelBytes.byteLength;
  if (!byteLength || byteLength > 1500 * 1024 * 1024) {
    throw new Error('The MODA ONNX file is empty or exceeds the 1.5GB import limit.');
  }
  validateModaManifest(manifest, fileName, byteLength);
  const actualHash = await sha256Hex(modelBytes);
  if (actualHash.toLowerCase() !== manifest.onnx_sha256.toLowerCase()) {
    throw new Error('The MODA ONNX file does not match the manifest SHA-256.');
  }
  const estimate = await navigator.storage?.estimate?.();
  if (estimate?.quota && estimate.usage !== undefined) {
    const free = estimate.quota - estimate.usage;
    if (free < byteLength * 1.15) {
      throw new Error('Insufficient browser storage for MODA. Free space: ' + (free / 1024 / 1024).toFixed(0) + 'MB.');
    }
  }

  const cache = await modelCache();
  const modelRequest = cacheRequest(MODEL_PATH);
  const manifestRequest = cacheRequest(MANIFEST_PATH);
  const previousModel = await cache.match(modelRequest);
  const previousManifest = await cache.match(manifestRequest);
  await releaseModaModel();
  const serializedManifest = JSON.stringify(manifest);
  try {
    await cache.put(modelRequest, new Response(modelBytes, {
      headers: {
        'Content-Type': 'application/octet-stream',
        'Content-Length': String(byteLength),
        'Cache-Control': 'no-store',
      },
    }));
    await cache.put(manifestRequest, new Response(serializedManifest, {
      headers: {
        'Content-Type': 'application/json',
        'Content-Length': String(new TextEncoder().encode(serializedManifest).byteLength),
        'Cache-Control': 'no-store',
      },
    }));
    sessionPromise = null;
    // Loading the ONNX session proves the imported file has a usable runtime contract.
    await getSession();
  } catch (error) {
    await Promise.all([
      previousModel ? cache.put(modelRequest, previousModel.clone()) : cache.delete(modelRequest),
      previousManifest ? cache.put(manifestRequest, previousManifest.clone()) : cache.delete(manifestRequest),
    ]);
    sessionPromise = null;
    throw error;
  }
  return {
    model_key: MODA_MODEL_KEY,
    model_revision: MODA_MODEL_REVISION,
    preprocessing_key: MODA_PREPROCESSING_KEY,
    bytes: byteLength,
  };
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
  return persistVerifiedModaBundle({
    fileName: onnxFile.name,
    buffer: await onnxFile.arrayBuffer(),
    manifest,
  });
}

export async function importModaBundleFromUrls({
  fetchImpl = globalThis.fetch,
  modelUrl = MODEL_PATH,
  manifestUrl = MANIFEST_PATH,
} = {}) {
  if (typeof fetchImpl !== 'function') throw new Error('Fetch is unavailable for automatic MODA import.');
  const options = {
    method: 'GET',
    credentials: 'same-origin',
    cache: 'no-store',
    headers: { Accept: 'application/octet-stream, application/json' },
  };
  const [modelResponse, manifestResponse] = await Promise.all([
    fetchImpl(modelUrl, options),
    fetchImpl(manifestUrl, options),
  ]);
  if (!modelResponse.ok || !manifestResponse.ok) {
    const failed = !modelResponse.ok ? modelResponse : manifestResponse;
    throw new Error(
      'Automatic MODA import could not find the ONNX + manifest bundle on this server '
      + '(HTTP ' + failed.status + '). Place both verified files under app/static/models/moda/ '
      + 'or use the manual import control.',
    );
  }
  const [buffer, manifest] = await Promise.all([
    modelResponse.arrayBuffer(),
    manifestResponse.json(),
  ]);
  const fileName = MODEL_PATH.split('/').pop();
  return persistVerifiedModaBundle({ fileName, buffer, manifest });
}

async function imageToTensor(blob, ort) {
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

export async function embedModaImage(blob, options = {}) {
  const runtime = await getSession(options);
  const { session, ort } = runtime;
  const tensor = await imageToTensor(blob, ort);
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
    execution_provider: runtime.provider,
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
    try { (await sessionPromise).session.release(); } catch { /* ignore release failures */ }
  }
  sessionPromise = null;
}
