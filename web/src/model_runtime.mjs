// Lazy browser runtime boundaries. Heavy model and Telegram packages are loaded only on demand.
const lazyModules = new Map();

function loadLazyModule(key, loader) {
  if (!lazyModules.has(key)) {
    const promise = loader().catch((error) => {
      lazyModules.delete(key);
      throw error;
    });
    lazyModules.set(key, promise);
  }
  return lazyModules.get(key);
}

const fashionClipModule = () => loadLazyModule('fashionclip', () => import('./inference_fashionclip.js'));
const modaModule = () => loadLazyModule('moda', () => import('./inference_moda.js'));
const safetyModule = () => loadLazyModule('safety', () => import('./inference_image_safety.js'));
const analysisModule = () => loadLazyModule('analysis', () => import('./image_analysis.js'));
const telegramRuntimeModule = () => loadLazyModule('telegram-runtime', async () => {
  const [client, sessions, transport] = await Promise.all([
    import('teleproto'),
    import('teleproto/sessions'),
    import('./telegram_transport.js'),
  ]);
  return {
    TelegramClient: client.TelegramClient,
    StringSession: sessions.StringSession,
    DiagnosticWebSocketTransport: transport.DiagnosticWebSocketTransport,
  };
});
const qrCodeModule = () => loadLazyModule('qr-code', () => import('qrcode'));

export async function getTelegramRuntime() { return telegramRuntimeModule(); }
export async function getQrCodeRuntime() { return qrCodeModule(); }

export async function embedFashionImage(...args) { return (await fashionClipModule()).embedFashionImage(...args); }
export async function getFashionClipRuntimeStatus(...args) { return (await fashionClipModule()).getFashionClipRuntimeStatus(...args); }
export async function releaseFashionClip(...args) { return (await fashionClipModule()).releaseFashionClip(...args); }
export async function checkModaModel(...args) { return (await modaModule()).checkModaModel(...args); }
export async function embedModaImage(...args) { return (await modaModule()).embedModaImage(...args); }
export async function getModaRuntimeStatus(...args) { return (await modaModule()).getModaRuntimeStatus(...args); }
export async function hasModaBundle(...args) { return (await modaModule()).hasModaBundle(...args); }
export async function importModaBundle(...args) { return (await modaModule()).importModaBundle(...args); }
export async function importModaBundleFromUrls(...args) { return (await modaModule()).importModaBundleFromUrls(...args); }
export async function releaseModaModel(...args) { return (await modaModule()).releaseModaModel(...args); }
export async function analyzeImageSafety(...args) { return (await safetyModule()).analyzeImageSafety(...args); }
export async function getImageSafetyRuntimeStatus(...args) { return (await safetyModule()).getImageSafetyRuntimeStatus(...args); }
export async function checkImageSafetyModel(...args) { return (await safetyModule()).checkImageSafetyModel(...args); }
export async function hasImageSafetyBundle(...args) { return (await safetyModule()).hasImageSafetyBundle(...args); }
export async function loadImageSafetyModel(...args) { return (await safetyModule()).loadImageSafetyModel(...args); }
export async function releaseImageSafetyModel(...args) { return (await safetyModule()).releaseImageSafetyModel(...args); }
export async function analyzeFashionImage(...args) { return (await analysisModule()).analyzeFashionImage(...args); }
export async function getAnalysisRuntimeStatus(...args) { return (await analysisModule()).getAnalysisRuntimeStatus(...args); }
export async function getAnalysisResourceStatus(...args) { return (await analysisModule()).getAnalysisResourceStatus(...args); }
export async function releaseAnalysisModels(...args) { return (await analysisModule()).releaseAnalysisModels(...args); }
