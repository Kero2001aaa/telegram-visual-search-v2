const DB_NAME = 'tvs-private-local-v2';
const DB_VERSION = 2;
let databasePromise;

function openDatabase() {
  if (!databasePromise) {
    databasePromise = new Promise((resolve, reject) => {
      const request = indexedDB.open(DB_NAME, DB_VERSION);
      request.onupgradeneeded = () => {
        const db = request.result;
        if (!db.objectStoreNames.contains('vault')) db.createObjectStore('vault');
        if (!db.objectStoreNames.contains('references')) db.createObjectStore('references', { keyPath: 'id' });
        if (!db.objectStoreNames.contains('state')) db.createObjectStore('state');
        if (!db.objectStoreNames.contains('thumbnails')) db.createObjectStore('thumbnails');
      };
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error);
    });
  }
  return databasePromise;
}

async function transaction(storeName, mode, operation) {
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(storeName, mode);
    const store = tx.objectStore(storeName);
    const request = operation(store);
    let result;
    if (request) {
      request.onsuccess = () => { result = request.result; };
      request.onerror = () => reject(request.error);
    }
    tx.oncomplete = () => resolve(result);
    tx.onerror = () => reject(tx.error);
    tx.onabort = () => reject(tx.error ?? new Error('IndexedDB transaction aborted'));
  });
}

export const localStore = {
  getVault: () => transaction('vault', 'readonly', (store) => store.get('telegram-vault')),
  putVault: (value) => transaction('vault', 'readwrite', (store) => store.put(value, 'telegram-vault')),
  clearVault: async () => {
    await transaction('vault', 'readwrite', (store) => store.delete('telegram-vault'));
    await transaction('vault', 'readwrite', (store) => store.delete('telegram-device-key'));
  },
  getDeviceKey: () => transaction('vault', 'readonly', (store) => store.get('telegram-device-key')),
  putDeviceKey: (value) => transaction('vault', 'readwrite', (store) => store.put(value, 'telegram-device-key')),
  getReferences: () => transaction('references', 'readonly', (store) => store.getAll()),
  putReference: (value) => transaction('references', 'readwrite', (store) => store.put(value)),
  deleteReference: (id) => transaction('references', 'readwrite', (store) => store.delete(id)),
  clearReferences: () => transaction('references', 'readwrite', (store) => store.clear()),
  getState: (key) => transaction('state', 'readonly', (store) => store.get(key)),
  putState: (key, value) => transaction('state', 'readwrite', (store) => store.put(value, key)),
  deleteState: (key) => transaction('state', 'readwrite', (store) => store.delete(key)),
  getThumbnail: (key) => transaction('thumbnails', 'readonly', (store) => store.get(key)),
  putThumbnail: (key, value) => transaction('thumbnails', 'readwrite', (store) => store.put(value, key)),
  deleteThumbnail: (key) => transaction('thumbnails', 'readwrite', (store) => store.delete(key)),
};

// Vault v2 uses a non-extractable device key stored in IndexedDB. The application
// unlock password does not derive or wrap this key. Keep PBKDF2 only to migrate v1 vaults.
async function deriveLegacyKey(passphrase, salt) {
  const material = await crypto.subtle.importKey(
    'raw', new TextEncoder().encode(passphrase), 'PBKDF2', false, ['deriveKey'],
  );
  return crypto.subtle.deriveKey(
    { name: 'PBKDF2', salt, iterations: 310_000, hash: 'SHA-256' },
    material,
    { name: 'AES-GCM', length: 256 },
    false,
    ['encrypt', 'decrypt'],
  );
}

async function getOrCreateDeviceKey() {
  let key = await localStore.getDeviceKey();
  if (key) return key;
  key = await crypto.subtle.generateKey({ name: 'AES-GCM', length: 256 }, false, ['encrypt', 'decrypt']);
  await localStore.putDeviceKey(key);
  return key;
}

export async function encryptVault(payload) {
  if (payload === undefined) throw new TypeError('A Telegram vault payload is required.');
  const key = await getOrCreateDeviceKey();
  const iv = crypto.getRandomValues(new Uint8Array(12));
  const plaintext = new TextEncoder().encode(JSON.stringify(payload));
  const ciphertext = await crypto.subtle.encrypt({ name: 'AES-GCM', iv }, key, plaintext);
  await localStore.putVault({
    version: 2,
    cipher: 'AES-256-GCM',
    keyStorage: 'non-extractable-indexeddb-device-key',
    iv: Array.from(iv),
    ciphertext: Array.from(new Uint8Array(ciphertext)),
    updated_at: new Date().toISOString(),
  });
}

export async function decryptVault(passphrase = '') {
  const envelope = await localStore.getVault();
  if (!envelope) return null;

  if (envelope.version === 2) {
    const key = await localStore.getDeviceKey();
    if (!key) throw new Error('مفتاح التشفير المحلي غير موجود. أعد إدخال بيانات Telegram.');
    try {
      const plaintext = await crypto.subtle.decrypt(
        { name: 'AES-GCM', iv: new Uint8Array(envelope.iv) },
        key,
        new Uint8Array(envelope.ciphertext),
      );
      return JSON.parse(new TextDecoder().decode(plaintext));
    } catch {
      throw new Error('تعذّر فك خزنة Telegram المحلية؛ قد تكون بيانات المتصفح تالفة.');
    }
  }

  if (envelope.version !== 1) throw new Error('Local Telegram vault version is not supported');
  if (!passphrase) throw new Error('يلزم إدخال كلمة مرور التطبيق مرة واحدة لترقية التخزين المحلي القديم.');
  const key = await deriveLegacyKey(passphrase, new Uint8Array(envelope.salt));
  let payload;
  try {
    const plaintext = await crypto.subtle.decrypt(
      { name: 'AES-GCM', iv: new Uint8Array(envelope.iv) },
      key,
      new Uint8Array(envelope.ciphertext),
    );
    payload = JSON.parse(new TextDecoder().decode(plaintext));
  } catch {
    throw new Error('تعذّر فك خزنة Telegram المحلية: كلمة المرور غير صحيحة أو البيانات تالفة');
  }
  await encryptVault(payload);
  return payload;
}
