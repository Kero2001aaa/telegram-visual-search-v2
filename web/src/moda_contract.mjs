export const MODA_MODEL_KEY = 'moda_fashion_distilled_512d_v1';
export const MODA_MODEL_REVISION = '5db870476a54eb48b5c24b4e17243c953fd03056';
export const MODA_PREPROCESSING_KEY = 'moda_siglip224_squash_bicubic_v1';
export const MODA_SOURCE_WEIGHTS_SHA256 = '8d446aacfe9b396c2e0be1a94539058bcf9b32b0a178733922eb00951dc118d7';
export const MODA_DIMENSIONS = 512;
export const MODA_IMAGE_SIZE = 224;

export function validateModaManifest(manifest, fileName, fileSize) {
  if (!manifest || typeof manifest !== 'object' || Array.isArray(manifest)) {
    throw new Error('MODA manifest is invalid JSON.');
  }
  const input = manifest.input || {};
  const output = manifest.output || {};
  const checks = [
    [manifest.schema_version === 1, 'Unsupported manifest schema.'],
    [manifest.model_key === MODA_MODEL_KEY, 'Wrong MODA model key.'],
    [manifest.model_revision === MODA_MODEL_REVISION, 'Wrong MODA model revision.'],
    [manifest.preprocessing_key === MODA_PREPROCESSING_KEY, 'Wrong MODA preprocessing profile.'],
    [manifest.source_weights_sha256 === MODA_SOURCE_WEIGHTS_SHA256, 'The manifest does not match the official checkpoint.'],
    [manifest.onnx_file === fileName, 'The ONNX filename does not match the manifest.'],
    [Number.isSafeInteger(manifest.onnx_bytes) && manifest.onnx_bytes === fileSize, 'The ONNX file size does not match the manifest.'],
    [/^[a-f0-9]{64}$/i.test(manifest.onnx_sha256 || ''), 'The ONNX SHA-256 is missing or invalid.'],
    [input.name === 'pixel_values', 'Unexpected MODA input name.'],
    [JSON.stringify(input.shape) === JSON.stringify([null, 3, 224, 224]), 'Unexpected MODA input shape.'],
    [input.layout === 'NCHW' && input.dtype === 'float32', 'Unexpected MODA input type.'],
    [JSON.stringify(input.range) === JSON.stringify([-1, 1]), 'Unexpected MODA input range.'],
    [input.rgb === true && input.resize === 'squash' && input.interpolation === 'bicubic', 'Unexpected MODA image preprocessing.'],
    [input.rescale === 1 / 255, 'Unexpected MODA image rescale.'],
    [JSON.stringify(input.mean) === JSON.stringify([0.5, 0.5, 0.5]), 'Unexpected MODA mean.'],
    [JSON.stringify(input.std) === JSON.stringify([0.5, 0.5, 0.5]), 'Unexpected MODA standard deviation.'],
    [output.name === 'image_embeds', 'Unexpected MODA output name.'],
    [JSON.stringify(output.shape) === JSON.stringify([null, MODA_DIMENSIONS]), 'Unexpected MODA output shape.'],
    [output.normalization === 'L2', 'MODA output must be L2-normalized.'],
    [manifest.license === 'MIT', 'The upstream MIT license metadata is missing.'],
  ];
  const failure = checks.find(([valid]) => !valid);
  if (failure) throw new Error(failure[1]);
  return true;
}

export function normalizeModaVector(values) {
  if (!values || values.length !== MODA_DIMENSIONS) {
    throw new Error('MODA must return exactly ' + MODA_DIMENSIONS + ' dimensions.');
  }
  const vector = Float32Array.from(values);
  let normSquared = 0;
  for (const value of vector) {
    if (!Number.isFinite(value)) throw new Error('MODA embedding contains a non-finite value.');
    normSquared += value * value;
  }
  const norm = Math.sqrt(normSquared);
  if (!Number.isFinite(norm) || norm < 0.98 || norm > 1.02) {
    throw new Error('MODA output is not L2-normalized (norm=' + norm + ').');
  }
  for (let index = 0; index < vector.length; index++) vector[index] /= norm;
  return Array.from(vector);
}

export function rgbaToModaTensorData(rgba, width = MODA_IMAGE_SIZE, height = MODA_IMAGE_SIZE) {
  const expected = width * height * 4;
  if (!rgba || rgba.length !== expected || width !== MODA_IMAGE_SIZE || height !== MODA_IMAGE_SIZE) {
    throw new Error('MODA preprocessing expects a 224×224 RGBA image.');
  }
  const plane = width * height;
  const chw = new Float32Array(3 * plane);
  for (let pixel = 0; pixel < plane; pixel++) {
    const offset = pixel * 4;
    chw[pixel] = (rgba[offset] / 255 - 0.5) / 0.5;
    chw[plane + pixel] = (rgba[offset + 1] / 255 - 0.5) / 0.5;
    chw[2 * plane + pixel] = (rgba[offset + 2] / 255 - 0.5) / 0.5;
  }
  return chw;
}
