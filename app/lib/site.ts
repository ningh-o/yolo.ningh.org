export const SITE = {
  name: 'YOLO Lab',
  shortName: 'YOLO/LAB',
  tagline: 'A field station for real-time vision.',
  description:
    'Learn the YOLO family, run official checkpoints in real time and compile your own .pt model — entirely in your browser.',
  domain: 'yolo.ningh.org',
  version: '0.1.0',
  // Static on purpose: rendering `new Date().getFullYear()` would bake one year
  // into the prerendered HTML and another into the hydrating client.
  copyrightYear: '2026',
  license: 'AGPL-3.0-or-later',
  sourceUrl: (import.meta.env.VITE_SOURCE_URL as string | undefined) ?? 'https://github.com/ningh-o/yolo.ningh.org',
  modelLicenses: [
    {
      name: 'Ultralytics YOLOv5 / v8 / YOLO11 / YOLO26',
      license: 'AGPL-3.0',
      url: 'https://github.com/ultralytics/ultralytics/blob/main/LICENSE',
    },
    {
      name: 'LiteRT.js',
      license: 'Apache-2.0',
      url: 'https://github.com/google-ai-edge/LiteRT',
    },
  ],
} as const;
