import { createOnnxSession, getOnnxRuntimeStatus } from './webgpu_runtime.mjs';
import { FASHIONCLIP_MODEL_PATH, readCachedFashionClipManifest } from './fashionclip_versioning.mjs';

const MODEL_URLS = [FASHIONCLIP_MODEL_PATH];
const SIZE = 224;
const MEAN = [0.48145466, 0.4578275, 0.40821073];
const STD = [0.26862954, 0.26130258, 0.27577711];
let sessionPromise = null;
let activeModelManifest = null;

async function getSession(modelUrl = null, options = {}) {
  if (modelUrl && modelUrl !== FASHIONCLIP_MODEL_PATH) {
    throw new Error('Unmanifested FashionCLIP URLs are not supported; use the verified local model cache.');
  }
  if (!sessionPromise) {
    sessionPromise = (async () => {
      activeModelManifest = await readCachedFashionClipManifest();
      if (!activeModelManifest) {
        throw new Error('FashionCLIP manifest is missing. Open the laptop model panel and verify/download the model before scanning.');
      }
      const modelUrls = modelUrl ? [modelUrl] : MODEL_URLS;
      const sourceErrors = [];
      for (const candidateUrl of modelUrls) {
        try {
          return await createOnnxSession('FashionCLIP', candidateUrl, {
            requireWebGPU: options.requireWebGPU === true,
            graphOptimizationLevel: 'all',
            enableCpuMemArena: true,
            enableMemPattern: true,
          });
        } catch (error) {
          // Strict WebGPU mode restricts execution providers inside
          // createOnnxSession; it must not disable trying the next model URL.
          sourceErrors.push(candidateUrl + ': ' + (error?.message || 'unknown loading error'));
        }
      }
      throw new Error(
        'FashionCLIP ONNX session could not be loaded from any configured source: '
        + (sourceErrors.join(' | ') || 'no model URLs configured'),
      );
    })();
  }
  try {
    let runtime = await sessionPromise;
    if (options.requireWebGPU && runtime.provider !== 'webgpu') {
      runtime.session.release();
      sessionPromise = null;
      return getSession(modelUrl, options);
    }
    return runtime;
  } catch (error) {
    sessionPromise = null;
    throw error;
  }
}

export function getFashionClipRuntimeStatus() {
  return getOnnxRuntimeStatus('FashionCLIP');
}

async function imageToTensor(blob, cropBox = null, ort) {
  const bitmap = await createImageBitmap(blob, { imageOrientation: 'from-image' });
  try {
    let sx = 0, sy = 0, sw = bitmap.width, sh = bitmap.height;
    if (cropBox && Array.isArray(cropBox) && cropBox.length === 4) {
      const [x1, y1, x2, y2] = cropBox.map(Number);
      sx = Math.max(0, Math.min(bitmap.width - 1, Math.floor(x1)));
      sy = Math.max(0, Math.min(bitmap.height - 1, Math.floor(y1)));
      sw = Math.max(1, Math.min(bitmap.width - sx, Math.ceil(x2 - x1)));
      sh = Math.max(1, Math.min(bitmap.height - sy, Math.ceil(y2 - y1)));
    } else {
      // Center-crop the same square on query and candidates to avoid embedding drift.
      const side = Math.min(bitmap.width, bitmap.height);
      sx = Math.floor((bitmap.width - side) / 2);
      sy = Math.floor((bitmap.height - side) / 2);
      sw = side;
      sh = side;
    }
    const canvas = document.createElement('canvas');
    canvas.width = SIZE;
    canvas.height = SIZE;
    const context = canvas.getContext('2d', { willReadFrequently: true });
    if (!context) throw new Error('Canvas 2D context is unavailable');
    context.imageSmoothingEnabled = true;
    context.imageSmoothingQuality = 'high';
    context.drawImage(bitmap, sx, sy, sw, sh, 0, 0, SIZE, SIZE);
    const rgba = context.getImageData(0, 0, SIZE, SIZE).data;
    const plane = SIZE * SIZE;
    const chw = new Float32Array(3 * plane);
    for (let i = 0; i < plane; i++) {
      const r = rgba[i * 4] / 255;
      const g = rgba[i * 4 + 1] / 255;
      const b = rgba[i * 4 + 2] / 255;
      chw[i] = (r - MEAN[0]) / STD[0];
      chw[plane + i] = (g - MEAN[1]) / STD[1];
      chw[2 * plane + i] = (b - MEAN[2]) / STD[2];
    }
    return new ort.Tensor('float32', chw, [1, 3, SIZE, SIZE]);
  } finally {
    bitmap.close?.();
  }
}

export function normalizeVector(values) {
  const vector = Float32Array.from(values);
  let normSquared = 0;
  for (const value of vector) {
    if (!Number.isFinite(value)) throw new Error('Embedding contains a non-finite value');
    normSquared += value * value;
  }
  const norm = Math.sqrt(normSquared);
  if (!Number.isFinite(norm) || norm === 0) throw new Error('Embedding has zero or invalid norm');
  for (let i = 0; i < vector.length; i++) vector[i] /= norm;
  return Array.from(vector);
}

export async function embedFashionImage(blob, options = {}) {
  const runtime = await getSession(options.modelUrl ?? null, options);
  const { session, ort } = runtime;
  const tensor = await imageToTensor(blob, options.cropBox ?? null, ort);
  const output = await session.run({ [session.inputNames[0]]: tensor });
  const outputTensor = output.image_embeds ?? output[session.outputNames[0]];
  if (!outputTensor?.data || outputTensor.data.length !== 512) {
    throw new Error(`Expected 512 dimensions; received ${outputTensor?.data?.length ?? 'no output'}`);
  }
  return {
    model_key: 'fashionclip2_vision_512_v1',
    model_revision: activeModelManifest.model_revision,
    preprocessing_key: 'fashionclip224_center_v1',
    embedding_kind: options.cropBox ? 'garment_crop' : 'global',
    crop_index: options.cropIndex ?? -1,
    crop_label: options.cropLabel ?? null,
    is_l2_normalized: true,
    execution_provider: runtime.provider,
    vector: normalizeVector(outputTensor.data),
  };
}

export async function releaseFashionClip() {
  if (sessionPromise) {
    try { (await sessionPromise).session.release(); } catch { /* no-op */ }
  }
  sessionPromise = null;
  activeModelManifest = null;
}
