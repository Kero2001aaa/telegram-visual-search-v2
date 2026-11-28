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
  clearVault: () => transaction('vault', 'readwrite', (store) => store.delete('telegram-vault')),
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

async function deriveKey(passphrase, salt) {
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

export async function encryptVault(passphrase, payload) {
  const salt = crypto.getRandomValues(new Uint8Array(16));
  const iv = crypto.getRandomValues(new Uint8Array(12));
  const key = await deriveKey(passphrase, salt);
  const plaintext = new TextEncoder().encode(JSON.stringify(payload));
  const ciphertext = await crypto.subtle.encrypt({ name: 'AES-GCM', iv }, key, plaintext);
  await localStore.putVault({
    version: 1,
    kdf: 'PBKDF2-SHA256-310000',
    cipher: 'AES-256-GCM',
    salt: Array.from(salt),
    iv: Array.from(iv),
    ciphertext: Array.from(new Uint8Array(ciphertext)),
    updated_at: new Date().toISOString(),
  });
}

export async function decryptVault(passphrase) {
  const envelope = await localStore.getVault();
  if (!envelope) return null;
  if (envelope.version !== 1) throw new Error('Local Telegram vault version is not supported');
  const salt = new Uint8Array(envelope.salt);
  const iv = new Uint8Array(envelope.iv);
  const ciphertext = new Uint8Array(envelope.ciphertext);
  const key = await deriveKey(passphrase, salt);
  try {
    const plaintext = await crypto.subtle.decrypt({ name: 'AES-GCM', iv }, key, ciphertext);
    return JSON.parse(new TextDecoder().decode(plaintext));
  } catch {
    throw new Error('تعذّر فك خزنة Telegram المحلية: كلمة المرور غير صحيحة أو البيانات تالفة');
  }
}
