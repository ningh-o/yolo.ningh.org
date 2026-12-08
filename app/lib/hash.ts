/** Lowercase hex SHA-256, used to verify downloaded graphs and cache compiled `.pt` sources. */
export async function sha256Hex(data: ArrayBuffer | ArrayBufferView): Promise<string> {
  // TS 5.9 types `Uint8Array<ArrayBufferLike>` as narrower than BufferSource;
  // every ArrayBufferView here is a valid digest input at runtime.
  const digest = await crypto.subtle.digest('SHA-256', data as BufferSource);
  const bytes = new Uint8Array(digest);
  let hex = '';
  for (const byte of bytes) hex += byte.toString(16).padStart(2, '0');
  return hex;
}
