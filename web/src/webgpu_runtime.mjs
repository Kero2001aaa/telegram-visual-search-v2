let adapterProbePromise = null;
const runtimeStatuses = new Map();

function getNavigatorGpu() {
  return globalThis.navigator?.gpu || null;
}

export async function probeWebGPU() {
  if (!adapterProbePromise) {
    adapterProbePromise = (async () => {
      const gpu = getNavigatorGpu();
      if (!gpu?.requestAdapter) {
        return { available: false, reason: 'navigator.gpu is unavailable', adapterInfo: null };
      }
      try {
        const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
        if (!adapter) {
          return { available: false, reason: 'No high-performance WebGPU adapter was returned', adapterInfo: null };
        }
        let rawInfo = adapter.info || null;
        if (!rawInfo && typeof adapter.requestAdapterInfo === 'function') {
          try { rawInfo = await adapter.requestAdapterInfo(); } catch { /* Adapter details are diagnostic only. */ }
        }
        const adapterInfo = rawInfo ? {
          vendor: String(rawInfo.vendor || ''),
          architecture: String(rawInfo.architecture || ''),
          device: String(rawInfo.device || ''),
          description: String(rawInfo.description || ''),
        } : null;
        return { available: true, reason: null, adapterInfo };
      } catch (error) {
        return {
          available: false,
          reason: error?.message || 'WebGPU adapter request failed',
          adapterInfo: null,
        };
      }
    })();
  }
  return adapterProbePromise;
}

async function importRuntime(provider) {
  if (provider === 'webgpu') {
    return import('onnxruntime-web/webgpu');
  }
  if (provider === 'wasm') {
    return import('onnxruntime-web/wasm');
  }
  throw new Error('Unsupported ONNX Runtime provider: ' + provider);
}

export async function createOnnxSession(modelKey, model, options = {}) {
  const { requireWebGPU = false, ...sessionOptions } = options;
  const capability = await probeWebGPU();
  if (requireWebGPU && !capability.available) {
    throw new Error('WebGPU is required for ' + modelKey + ' but is unavailable: ' + (capability.reason || 'unknown reason'));
  }

  const providers = requireWebGPU
    ? ['webgpu']
    : (capability.available ? ['webgpu', 'wasm'] : ['wasm']);
  let lastError = null;

  for (const provider of providers) {
    try {
      const ort = await importRuntime(provider);
      // ORT's WebGPU build still relies on its WASM core / helper assets.
      // Serve the matching binaries locally for both provider bundles.
      ort.env.wasm.wasmPaths = '/static/ort/';
      if (provider === 'wasm') {
        ort.env.wasm.numThreads = 1;
      }
      const session = await ort.InferenceSession.create(model, {
        ...sessionOptions,
        executionProviders: [provider],
      });
      const status = {
        model: modelKey,
        provider,
        webgpuAvailable: capability.available,
        adapterInfo: capability.adapterInfo,
        fallbackUsed: provider !== 'webgpu' && capability.available,
        fallbackReason: provider === 'webgpu' ? null : (
          capability.available ? (lastError?.message || 'WebGPU session initialization failed') : capability.reason
        ),
      };
      runtimeStatuses.set(modelKey, status);
      return { ort, session, provider, status };
    } catch (error) {
      lastError = error;
      if (provider === 'webgpu') {
        runtimeStatuses.set(modelKey, {
          model: modelKey,
          provider: 'initializing',
          webgpuAvailable: capability.available,
          adapterInfo: capability.adapterInfo,
          fallbackUsed: false,
          fallbackReason: error?.message || 'WebGPU session initialization failed',
        });
      }
    }
  }

  runtimeStatuses.set(modelKey, {
    model: modelKey,
    provider: 'failed',
    webgpuAvailable: capability.available,
    adapterInfo: capability.adapterInfo,
    fallbackUsed: false,
    fallbackReason: lastError?.message || 'ONNX Runtime session initialization failed',
  });
  throw new Error(modelKey + ' ONNX session initialization failed: ' + (lastError?.message || 'unknown error'));
}

export function getOnnxRuntimeStatus(modelKey) {
  return runtimeStatuses.get(modelKey) || {
    model: modelKey,
    provider: 'not_initialized',
    webgpuAvailable: null,
    adapterInfo: null,
    fallbackUsed: false,
    fallbackReason: null,
  };
}
