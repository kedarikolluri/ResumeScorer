export const SESSION_STORAGE_KEY = "resume_matcher_session_id";
const SESSION_ID_PATTERN = /^[A-Za-z0-9-]{16,64}$/;

function generateFallbackUuid(): string {
  const cryptoObj = globalThis.crypto;
  if (cryptoObj && typeof cryptoObj.getRandomValues === "function") {
    const bytes = new Uint8Array(16);
    cryptoObj.getRandomValues(bytes);
    // RFC 4122 v4 variant bits
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    const hex = Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
    return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
  }
  const segments = [8, 4, 4, 4, 12];
  return segments
    .map((len) =>
      Array.from({ length: len }, () =>
        Math.floor(Math.random() * 16).toString(16),
      ).join(""),
    )
    .join("-");
}

export function generateSessionId(): string {
  const cryptoObj = globalThis.crypto;
  if (cryptoObj && typeof cryptoObj.randomUUID === "function") {
    return cryptoObj.randomUUID();
  }
  return generateFallbackUuid();
}

export function getOrCreateSessionId(): string {
  try {
    const existing = globalThis.localStorage?.getItem(SESSION_STORAGE_KEY);
    if (existing && SESSION_ID_PATTERN.test(existing)) {
      return existing;
    }
  } catch {
    // localStorage may be unavailable in restricted contexts.
  }

  const created = generateSessionId();
  try {
    globalThis.localStorage?.setItem(SESSION_STORAGE_KEY, created);
  } catch {
    // Ignore storage write errors and return the generated session ID for this page.
  }
  return created;
}
