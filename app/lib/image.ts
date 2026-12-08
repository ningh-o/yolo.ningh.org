/** Decode through one stable user-facing message when the browser rejects bytes. */
async function decodeBitmap(blob: Blob): Promise<ImageBitmap> {
  try {
    return await createImageBitmap(blob);
  } catch {
    throw new Error('This image could not be decoded.');
  }
}

/** Decode image dimensions without keeping the decoded bitmap around. */
export async function imageDimensions(blob: Blob): Promise<{ width: number; height: number }> {
  const bitmap = await decodeBitmap(blob);
  const dimensions = { width: bitmap.width, height: bitmap.height };
  bitmap.close();
  return dimensions;
}

/** Downscale to a thumbnail data URL for grids. */
export async function thumbnailDataUrl(blob: Blob, maxSize = 320): Promise<string> {
  const bitmap = await decodeBitmap(blob);
  const scale = Math.min(1, maxSize / Math.max(bitmap.width, bitmap.height));
  const canvas = document.createElement('canvas');
  canvas.width = Math.max(1, Math.round(bitmap.width * scale));
  canvas.height = Math.max(1, Math.round(bitmap.height * scale));
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Canvas 2D is unavailable.');
  ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  bitmap.close();
  return canvas.toDataURL('image/jpeg', 0.82);
}

export function canvasToBlob(canvas: HTMLCanvasElement, type = 'image/jpeg', quality = 0.9): Promise<Blob> {
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => (blob ? resolve(blob) : reject(new Error('Could not encode the canvas.'))), type, quality);
  });
}

export async function urlToBlob(url: string): Promise<Blob> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Image request failed (${response.status}).`);
  return response.blob();
}

export function createCanvas(width: number, height: number): HTMLCanvasElement {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  return canvas;
}

export function drawImageFitted(
  ctx: CanvasRenderingContext2D,
  source: CanvasImageSource,
  width: number,
  height: number,
): void {
  ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height);
  const scale = Math.min(ctx.canvas.width / width, ctx.canvas.height / height);
  const w = width * scale;
  const h = height * scale;
  ctx.drawImage(source, (ctx.canvas.width - w) / 2, (ctx.canvas.height - h) / 2, w, h);
}

/** Read a FileList / drop event into image records, skipping unreadable files. */
export async function prepareImageFiles(
  files: File[],
): Promise<{ name: string; blob: Blob; width: number; height: number }[]> {
  const results: { name: string; blob: Blob; width: number; height: number }[] = [];
  for (const file of files) {
    if (!file.type.startsWith('image/')) continue;
    try {
      const dimensions = await imageDimensions(file);
      if (dimensions.width < 8 || dimensions.height < 8) continue;
      results.push({ name: file.name, blob: file, ...dimensions });
    } catch {
      // Unreadable image formats are skipped rather than failing the batch.
    }
  }
  return results;
}
