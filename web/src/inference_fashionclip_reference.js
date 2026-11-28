/*
 * Browser-local FashionCLIP ONNX image embedding helper.
 * Requires: npm install onnxruntime-web
 * Model file: weights/fashionclip/vision_model.onnx
 * Expected model I/O (from Frapic split ONNX model card):
 *   pixel_values: float32 [B,3,224,224] -> image_embeds: float32 [B,512]
 * Candidate image bytes remain in the browser. Send the returned vector + metadata only.
 */
import * as ort from 'onnxruntime-web';

const MEAN = [0.48145466, 0.4578275, 0.40821073];
const STD = [0.26862954, 0.26130258, 0.27577711];
const SIZE = 224;
let cachedSession = null;

export async function loadFashionClip(modelUrl = '/models/fashionclip/vision_model.onnx') {
  if (cachedSession) return cachedSession;
  try {
    cachedSession = await ort.InferenceSession.create(modelUrl, { executionProviders: ['webgpu', 'wasm'] });
  } catch (error) {
    // Some mobile browsers or ONNX Runtime builds do not expose WebGPU.
    cachedSession = await ort.InferenceSession.create(modelUrl, { executionProviders: ['wasm'] });
  }
  const input = cachedSession.inputNames[0];
  const output = cachedSession.outputNames[0];
  if (!input || !output) throw new Error('FashionCLIP ONNX model has no input/output names');
  return cachedSession;
}

async function imageToTensor(blob) {
  const bitmap = await createImageBitmap(blob, { imageOrientation: 'from-image' });
  const scale = SIZE / Math.min(bitmap.width, bitmap.height);
  const resizedW = Math.round(bitmap.width * scale);
  const resizedH = Math.round(bitmap.height * scale);
  const canvas = typeof OffscreenCanvas !== 'undefined'
    ? new OffscreenCanvas(SIZE, SIZE)
    : Object.assign(document.createElement('canvas'), { width: SIZE, height: SIZE });
  canvas.width = SIZE; canvas.height = SIZE;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  const tmp = typeof OffscreenCanvas !== 'undefined'
    ? new OffscreenCanvas(resizedW, resizedH)
    : Object.assign(document.createElement('canvas'), { width: resizedW, height: resizedH });
  tmp.width = resizedW; tmp.height = resizedH;
  const tctx = tmp.getContext('2d');
  tctx.imageSmoothingEnabled = true;
  tctx.imageSmoothingQuality = 'high';
  tctx.drawImage(bitmap, 0, 0, resizedW, resizedH);
  const sx = Math.floor((resizedW - SIZE) / 2);
  const sy = Math.floor((resizedH - SIZE) / 2);
  ctx.drawImage(tmp, sx, sy, SIZE, SIZE, 0, 0, SIZE, SIZE);
  const rgba = ctx.getImageData(0, 0, SIZE, SIZE).data;
  bitmap.close?.();
  const chw = new Float32Array(3 * SIZE * SIZE);
  const plane = SIZE * SIZE;
  for (let i = 0; i < plane; i++) {
    const r = rgba[i * 4] / 255;
    const g = rgba[i * 4 + 1] / 255;
    const b = rgba[i * 4 + 2] / 255;
    chw[i] = (r - MEAN[0]) / STD[0];
    chw[plane + i] = (g - MEAN[1]) / STD[1];
    chw[2 * plane + i] = (b - MEAN[2]) / STD[2];
  }
  return new ort.Tensor('float32', chw, [1, 3, SIZE, SIZE]);
}

export function l2Normalize(values) {
  const out = Float32Array.from(values);
  let norm2 = 0;
  for (const value of out) norm2 += value * value;
  const norm = Math.sqrt(norm2);
  if (!Number.isFinite(norm) || norm === 0) throw new Error('Invalid zero/non-finite FashionCLIP embedding');
  for (let i = 0; i < out.length; i++) out[i] /= norm;
  return Array.from(out);
}

export async function embedFashionImage(blob, modelUrl) {
  const session = await loadFashionClip(modelUrl);
  const inputTensor = await imageToTensor(blob);
  const feeds = { [session.inputNames[0]]: inputTensor };
  const result = await session.run(feeds);
  const output = result.image_embeds || result[session.outputNames[0]];
  if (!output?.data || output.data.length !== 512) {
    throw new Error(`Expected 512 FashionCLIP dimensions; received ${output?.data?.length ?? 'no output'}`);
  }
  return {
    model_key: 'fashionclip2_vision_512_v1',
    model_revision: 'main',
    embedding_kind: 'global',
    embedding_dimensions: 512,
    normalized: true,
    embedding: l2Normalize(output.data),
  };
}
