/**
 * Media acquisition for the playground. Each helper hands back the resource it
 * created, so the page can release it deterministically when the source
 * changes or the component unmounts. No module-level state lives here.
 */

import type { Language } from '@/lib/i18n';
import { pick } from '@/lib/i18n';
import type { LitertTask } from '@/lib/inference/litert-assets';
import type { Facing } from './lib';

export interface SampleSource {
  id: string;
  label: string;
  path: string;
  hint: { en: string; zh: string };
}

export const SAMPLE_SOURCES: SampleSource[] = [
  {
    id: 'zidane',
    label: 'zidane.jpg',
    path: 'samples/zidane.jpg',
    hint: { en: 'Two people', zh: '两个人' },
  },
  {
    id: 'baseball',
    label: 'baseball.jpg',
    path: 'samples/baseball.jpg',
    hint: { en: 'Two runners, full bodies in motion', zh: '两名跑动中的球员，全身动作' },
  },
  {
    id: 'bear',
    label: 'bear.jpg',
    path: 'samples/bear.jpg',
    hint: { en: 'One clear subject', zh: '单一主体' },
  },
  {
    id: 'bus',
    label: 'bus.jpg',
    path: 'samples/bus.jpg',
    hint: { en: 'Street scene, many small objects', zh: '街景，小目标多' },
  },
  {
    id: 'boats',
    label: 'boats.jpg',
    path: 'samples/boats.jpg',
    hint: { en: 'Marina from above — boats at every angle', zh: '航拍码头——船只朝向各异' },
  },
  {
    id: 'vehicles',
    label: 'vehicles.jpg',
    path: 'samples/vehicles.jpg',
    hint: { en: 'Aerial traffic — cars at every orientation', zh: '航拍车流——车辆朝向各异' },
  },
  {
    id: 'home-objects',
    label: 'home-objects.jpg',
    path: 'samples/home-objects.jpg',
    hint: { en: 'Indoor room, several object categories', zh: '室内房间，多种物体类别' },
  },
  {
    id: 'african-wildlife',
    label: 'african-wildlife.jpg',
    path: 'samples/african-wildlife.jpg',
    hint: { en: 'Elephant and keepers, large clear subjects', zh: '大象与饲养员，主体大而清晰' },
  },
];

/**
 * Ordered samples per task: membership is the suitability list, and the first
 * entry is the demo a task switch loads. Order follows measured results — for
 * example, the aerial scenes stay out of detect (COCO finds nothing usable in
 * them) and the wildlife frame leads seg because its masks are clean.
 */
export const TASK_SAMPLES: Record<LitertTask, readonly string[]> = {
  detect: ['bus', 'zidane', 'african-wildlife', 'home-objects', 'baseball', 'bear'],
  pose: ['zidane', 'baseball'],
  obb: ['boats', 'vehicles'],
  seg: ['african-wildlife', 'bear', 'zidane', 'baseball'],
  sem: ['bus'],
  depth: ['bus'],
  cls: ['bear', 'african-wildlife', 'home-objects', 'zidane'],
};

const SAMPLES_BY_ID = new Map(SAMPLE_SOURCES.map((sample) => [sample.id, sample]));

export function samplesForTask(task: LitertTask): SampleSource[] {
  return TASK_SAMPLES[task]
    .map((id) => SAMPLES_BY_ID.get(id))
    .filter((sample): sample is SampleSource => sample !== undefined);
}

export function demoSampleForTask(task: LitertTask): SampleSource | undefined {
  return samplesForTask(task)[0];
}

export function sampleUrl(sample: SampleSource): string {
  return `${import.meta.env.BASE_URL}${sample.path}`;
}

/**
 * Decode an image into a canvas at its native resolution. The page keeps that
 * canvas as its frame source: `detect()` transfers an ImageBitmap, so the
 * bitmap itself cannot be reused for the next frame.
 */
export async function decodeImageFrame(blob: Blob, language: Language = 'en'): Promise<HTMLCanvasElement> {
  let bitmap: ImageBitmap | null = null;
  try {
    bitmap = await createImageBitmap(blob);
  } catch {
    // Contract message; `localizeError` owns the Chinese rendering.
    throw new Error('This image could not be decoded.');
  }
  try {
    if (bitmap.width < 2 || bitmap.height < 2) {
      throw new Error(pick(language, 'This image is too small to run detection on.', '这张图片太小，无法运行检测。'));
    }
    const canvas = document.createElement('canvas');
    canvas.width = bitmap.width;
    canvas.height = bitmap.height;
    const ctx = canvas.getContext('2d');
    if (!ctx)
      throw new Error(pick(language, 'Canvas 2D is unavailable in this browser.', '这个浏览器不支持 Canvas 2D。'));
    ctx.drawImage(bitmap, 0, 0);
    return canvas;
  } finally {
    bitmap.close();
  }
}

export function cameraSupported(): boolean {
  return typeof navigator !== 'undefined' && typeof navigator.mediaDevices?.getUserMedia === 'function';
}

export async function openCameraStream(facing: Facing, language: Language = 'en'): Promise<MediaStream> {
  if (!cameraSupported()) {
    throw new Error(
      pick(
        language,
        'This browser does not expose camera capture. It needs HTTPS or localhost.',
        '这个浏览器没有开放摄像头采集。它需要 HTTPS 或 localhost。',
      ),
    );
  }
  return navigator.mediaDevices.getUserMedia({
    audio: false,
    video: {
      facingMode: { ideal: facing },
      width: { ideal: 1280 },
      height: { ideal: 720 },
    },
  });
}

/**
 * Why a video element failed, by `MediaError.code`. Never surfaces the
 * browser's internal demuxer string, which differs per engine and leaks build
 * diagnostics into the UI. Codes 3 (decode) and 4 (src not supported) mean the
 * codec is the problem; everything else is a generic playback failure. The
 * contract messages stay English and `localizeError` translates them.
 */
export function describeMediaError(code: number | undefined): string {
  if (code === 3 || code === 4) {
    return "This video's codec is not supported by this browser. Try an H.264 MP4 or WebM.";
  }
  return 'The browser could not play this media.';
}

function waitForMetadata(video: HTMLVideoElement, language: Language, timeoutMs = 15_000): Promise<void> {
  if (video.readyState >= HTMLMediaElement.HAVE_METADATA && video.videoWidth > 0) return Promise.resolve();
  return new Promise<void>((resolve, reject) => {
    const cleanup = () => {
      window.clearTimeout(timer);
      video.removeEventListener('loadedmetadata', onReady);
      video.removeEventListener('error', onError);
    };
    const onReady = () => {
      cleanup();
      resolve();
    };
    const onError = () => {
      cleanup();
      reject(new Error(describeMediaError(video.error?.code)));
    };
    const timer = window.setTimeout(() => {
      cleanup();
      reject(
        new Error(pick(language, 'The media did not start within 15 seconds.', '这段媒体在 15 秒内没有开始播放。')),
      );
    }, timeoutMs);
    video.addEventListener('loadedmetadata', onReady);
    video.addEventListener('error', onError);
  });
}

/** Attach a camera or screen stream and wait for the first frame. */
export async function attachStream(
  video: HTMLVideoElement,
  stream: MediaStream,
  language: Language = 'en',
): Promise<void> {
  video.loop = false;
  video.muted = true;
  video.playsInline = true;
  video.srcObject = stream;
  await waitForMetadata(video, language);
  await video.play().catch(() => {
    // Autoplay of a muted inline stream is allowed everywhere; a blocked play()
    // still leaves the element with metadata so frames can be drawn.
  });
}

/** Attach a local video file and start looping it. */
export async function attachVideoFile(video: HTMLVideoElement, url: string, language: Language = 'en'): Promise<void> {
  video.srcObject = null;
  video.loop = true;
  video.muted = true;
  video.playsInline = true;
  video.src = url;
  await waitForMetadata(video, language);
  await video.play().catch(() => {
    throw new Error('The browser could not play this media.');
  });
}

/** Stop the element, detach its sources and drop decoded frames. */
export function releaseVideo(video: HTMLVideoElement | null): void {
  if (!video) return;
  video.pause();
  video.srcObject = null;
  video.removeAttribute('src');
  try {
    video.load();
  } catch {
    // Loading an empty element throws in some browsers; the state is already clean.
  }
}

export function stopStream(stream: MediaStream | null): void {
  if (!stream) return;
  for (const track of stream.getTracks()) track.stop();
}

/** Turn a getUserMedia rejection into an actionable sentence. */
export function describeCaptureError(error: unknown, language: Language = 'en'): string {
  const name =
    typeof error === 'object' && error !== null && 'name' in error ? String((error as { name: unknown }).name) : '';
  switch (name) {
    case 'NotAllowedError':
    case 'SecurityError':
      return pick(
        language,
        'Camera access was blocked. Allow the camera in the browser address bar, then try again.',
        '摄像头访问被阻止。请在浏览器地址栏允许摄像头后重试。',
      );
    case 'NotFoundError':
    case 'DevicesNotFoundError':
      return pick(
        language,
        'No camera was found on this device. Pick a sample, an image or a video instead.',
        '在这台设备上没有找到摄像头。请改用示例、图片或视频。',
      );
    case 'NotReadableError':
    case 'TrackStartError':
    case 'AbortError':
      return pick(
        language,
        'The camera is already in use by another app or tab. Close it and retry.',
        '摄像头已被其他应用或标签页占用。关闭它后重试。',
      );
    case 'OverconstrainedError':
    case 'ConstraintNotSatisfiedError':
      return pick(
        language,
        'This camera cannot provide a video stream the browser accepts.',
        '这个摄像头无法提供浏览器可接受的视频流。',
      );
    case 'NotSupportedError':
      return pick(
        language,
        'Camera capture is unavailable here. It needs HTTPS or localhost.',
        '这里无法使用摄像头采集。它需要 HTTPS 或 localhost。',
      );
    default:
      break;
  }
  if (error instanceof Error && error.message) return error.message;
  return pick(language, 'The camera could not be started.', '摄像头无法启动。');
}
