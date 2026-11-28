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


function cubicWeight(distance) {
  const value = Math.abs(distance);
  if (value < 1) return ((1.5 * value - 2.5) * value) * value + 1;
  if (value < 2) return (((-0.5 * value + 2.5) * value - 4) * value) + 2;
  return 0;
}

function buildBicubicContributors(sourceSize, targetSize = MODA_IMAGE_SIZE) {
  if (!Number.isInteger(sourceSize) || sourceSize < 1) {
    throw new Error('Invalid MODA source image dimension.');
  }
  const scale = sourceSize / targetSize;
  const filterScale = Math.max(1, scale);
  const support = 2 * filterScale;
  const result = [];
  for (let target = 0; target < targetSize; target++) {
    const center = (target + 0.5) * scale;
    const first = Math.max(0, Math.ceil(center - support - 0.5));
    const last = Math.min(sourceSize - 1, Math.floor(center + support - 0.5));
    const weights = [];
    let total = 0;
    for (let source = first; source <= last; source++) {
      const weight = cubicWeight((source + 0.5 - center) / filterScale);
      if (weight !== 0) {
        weights.push([source, weight]);
        total += weight;
      }
    }
    if (!weights.length || !Number.isFinite(total) || total === 0) {
      throw new Error('Could not calculate MODA bicubic resize coefficients.');
    }
    result.push(weights.map(([index, weight]) => [index, weight / total]));
  }
  return result;
}

export function resizeRgbaToModaTensorData(rgba, sourceWidth, sourceHeight) {
  if (!rgba || sourceWidth < 1 || sourceHeight < 1
      || rgba.length !== sourceWidth * sourceHeight * 4
      || sourceWidth * sourceHeight > 40_000_000) {
    throw new Error('Invalid or oversized MODA source image.');
  }
  const horizontal = buildBicubicContributors(sourceWidth);
  const vertical = buildBicubicContributors(sourceHeight);
  const target = MODA_IMAGE_SIZE;
  const intermediate = new Float32Array(sourceHeight * target * 3);

  // Separable bicubic resampling (Keys a=-0.5), with antialias support when downscaling.
  for (let y = 0; y < sourceHeight; y++) {
    const rowOffset = y * sourceWidth * 4;
    const targetRowOffset = y * target * 3;
    for (let x = 0; x < target; x++) {
      const coefficients = horizontal[x];
      let red = 0, green = 0, blue = 0;
      for (const [sx, weight] of coefficients) {
        const offset = rowOffset + sx * 4;
        red += rgba[offset] * weight;
        green += rgba[offset + 1] * weight;
        blue += rgba[offset + 2] * weight;
      }
      const output = targetRowOffset + x * 3;
      intermediate[output] = Math.max(0, Math.min(255, Math.round(red)));
      intermediate[output + 1] = Math.max(0, Math.min(255, Math.round(green)));
      intermediate[output + 2] = Math.max(0, Math.min(255, Math.round(blue)));
    }
  }

  const plane = target * target;
  const chw = new Float32Array(3 * plane);
  for (let y = 0; y < target; y++) {
    const coefficients = vertical[y];
    for (let x = 0; x < target; x++) {
      let red = 0, green = 0, blue = 0;
      for (const [sy, weight] of coefficients) {
        const offset = (sy * target + x) * 3;
        red += intermediate[offset] * weight;
        green += intermediate[offset + 1] * weight;
        blue += intermediate[offset + 2] * weight;
      }
      const output = y * target + x;
      chw[output] = (Math.max(0, Math.min(255, Math.round(red))) / 255 - 0.5) / 0.5;
      chw[plane + output] = (Math.max(0, Math.min(255, Math.round(green))) / 255 - 0.5) / 0.5;
      chw[2 * plane + output] = (Math.max(0, Math.min(255, Math.round(blue))) / 255 - 0.5) / 0.5;
    }
  }
  return chw;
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
