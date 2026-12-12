import { createContext, type ReactNode, useCallback, useContext, useEffect, useMemo, useState } from 'react';
import { flushSync } from 'react-dom';

export type Language = 'en' | 'zh';

interface LanguageContextValue {
  language: Language;
  setLanguage: (language: Language) => void;
}

const LanguageContext = createContext<LanguageContextValue | null>(null);
export const LANGUAGE_STORAGE_KEY = 'yolo-lab-language';

export function LanguageProvider({ children }: { children: ReactNode }) {
  const [language, setLanguageState] = useState<Language>('en');

  useEffect(() => {
    const stored = window.localStorage.getItem(LANGUAGE_STORAGE_KEY);
    if (stored === 'zh' || stored === 'en') {
      setLanguageState(stored);
      return;
    }
    if (navigator.language.toLowerCase().startsWith('zh')) setLanguageState('zh');
  }, []);

  useEffect(() => {
    document.documentElement.lang = language === 'zh' ? 'zh-CN' : 'en';
    // The inline head script hides the English prerender from non-English
    // visitors. Only the rendered Chinese may lift the hide — doing it while
    // the tree is still English would flash the prerender for one frame.
    if (language === 'zh') document.documentElement.style.visibility = '';
  }, [language]);

  const setLanguage = useCallback((next: Language) => {
    const apply = () => {
      flushSync(() => {
        setLanguageState(next);
      });
      window.localStorage.setItem(LANGUAGE_STORAGE_KEY, next);
    };
    // A language swap re-renders every string on screen; a view transition
    // cross-fades the two layouts instead of snapping them. Browsers without
    // the API (and reduced-motion users, via the global animation override)
    // get the plain swap.
    if (typeof document !== 'undefined' && typeof document.startViewTransition === 'function') {
      document.startViewTransition(apply);
    } else {
      apply();
    }
  }, []);

  const value = useMemo(() => ({ language, setLanguage }), [language, setLanguage]);
  return <LanguageContext.Provider value={value}>{children}</LanguageContext.Provider>;
}

export function useLanguage(): LanguageContextValue {
  const value = useContext(LanguageContext);
  return value ?? { language: 'en', setLanguage: () => undefined };
}

export function pick(language: Language, en: string, zh: string): string {
  return language === 'zh' ? zh : en;
}

export const NAV_TEXT: Record<string, { en: string; zh: string }> = {
  Home: { en: 'Home', zh: '首页' },
  Playground: { en: 'Playground', zh: '推理台' },
  Engine: { en: 'Engine', zh: '引擎' },
  'Model zoo': { en: 'Model zoo', zh: '模型库' },
  Curriculum: { en: 'Curriculum', zh: '课程' },
  Evolution: { en: 'Evolution', zh: '演进' },
  Compare: { en: 'Compare', zh: '对比' },
  Glossary: { en: 'Glossary', zh: '术语表' },
  'About & license': { en: 'About & license', zh: '关于与许可' },
  About: { en: 'About', zh: '关于' },
  'Not found': { en: 'Not found', zh: '未找到页面' },
  'Real-time inference': { en: 'Real-time inference', zh: '实时推理' },
  'Browser graph runtime': { en: 'Browser graph runtime', zh: '浏览器计算图运行时' },
  Checkpoints: { en: 'Checkpoints', zh: '检查点' },
  History: { en: 'History', zh: '历史' },
  Architectures: { en: 'Architectures', zh: '架构' },
  Reference: { en: 'Reference', zh: '参考' },
  'License & limits': { en: 'License & limits', zh: '许可与说明' },
  Introduction: { en: 'Introduction', zh: '介绍' },
  Intro: { en: 'Intro', zh: '介绍' },
  Learn: { en: 'Learn', zh: '学习' },
  Showcase: { en: 'Showcase', zh: '展示' },
  'LOCAL STORAGE': { en: 'LOCAL STORAGE', zh: '本地存储' },
  'Nothing is uploaded automatically; exports are initiated by you.': {
    en: 'Nothing is uploaded automatically; exports are initiated by you.',
    zh: '不会自动上传任何内容；导出由你主动发起。',
  },
};

export function t(key: string, language: Language): string {
  return NAV_TEXT[key]?.[language] ?? key;
}

/**
 * Chinese text for the errors this app throws on purpose.
 *
 * Thrown messages stay English in code, because they are also developer
 * diagnostics; the UI is what has to be bilingual. Exact strings and patterns
 * cover every user-visible message the engine, importer, exporter, inference
 * worker and download paths can show. Anything not listed falls back to a
 * generic Chinese sentence rather than leaking English prose into a
 * Chinese-mode screen — switch the UI to English to read the raw message.
 */
const ERROR_TEXT_ZH: Record<string, string> = {
  'Canvas 2D is unavailable in this browser.': '当前浏览器无法使用 Canvas 2D。',
  'Canvas 2D is unavailable.': '当前浏览器无法使用 Canvas 2D。',
  'No model is loaded.': '尚未加载模型。',
  'Load a model before running inference.': '请先加载模型再运行推理。',
  'The model file is empty.': '模型文件是空的。',
  'Superseded by a newer model load.': '已被更新的模型加载请求取代。',
  'The inference worker crashed.': '推理线程崩溃了，请重新加载模型。',
  'The inference worker crashed. Reload the model to continue.': '推理线程崩溃了。请重新加载模型以继续。',
  'The inference worker was terminated.': '推理线程已被终止。',
  'The model finished loading but its metadata was lost.': '模型已加载完成，但其元数据丢失了。',
  'The LiteRT graph exposes no input tensor.': 'LiteRT 计算图没有输入张量。',
  'engine manifest: models is not an array': '引擎清单格式不正确：models 不是数组。',
  'engine manifest: not an object': '引擎清单格式不正确。',

  // .pt import and compilation
  'This .pt file is too large for the browser checkpoint reader (max 512 MB).':
    '这个 .pt 文件超出了浏览器检查点读取器的上限（最大 512 MB）。',
  'This is not a ZIP-based PyTorch .pt checkpoint.': '这不是基于 ZIP 的 PyTorch .pt 检查点。',
  'The .pt archive has no data.pkl.': '这个 .pt 归档中没有 data.pkl。',
  'The .pt top-level object is not a checkpoint dictionary.': '.pt 的顶层对象不是检查点字典。',
  'The .pt archive has no serialized model object.': '.pt 归档中没有序列化的模型对象。',
  'Could not identify the YOLO family and size from this .pt file. Only official Ultralytics checkpoints are supported; rename the file to its official name (for example yolo11n.pt).':
    '无法从这个 .pt 文件识别 YOLO 家族与规模。仅支持官方 Ultralytics 检查点；请将文件重命名为官方名称（例如 yolo11n.pt）。',
  'This .pt file is corrupt or truncated.': '这个 .pt 文件已损坏或被截断。',
  'This .pt checkpoint is too large to compile in this browser.': '这个 .pt 检查点过大，无法在此浏览器中编译。',
  'The compiled LiteRT bytes for this model are missing. Compile it again.':
    '这个模型的已编译 LiteRT 字节缺失。请重新编译。',
  'That compiled model is no longer stored in this browser.': '那个已编译模型已不再保存在此浏览器中。',
  'Not enough storage in this browser for this compiled model. Delete a compiled model in Your models or choose a smaller checkpoint.':
    '此浏览器存储空间不足，无法保存这个已编译模型。请在“你的模型”中删除一个已编译模型，或选择更小的检查点。',
  'Unsupported engine template format.': '不支持的引擎模板格式。',
  'The exporter produced an empty model.': '导出器生成了空模型。',

  // Inference, loading and downloads
  'Could not load the LiteRT model inventory. Check your connection and try again.':
    '无法加载 LiteRT 模型清单。请检查网络连接后重试。',
  'The model download failed its integrity check.': '模型下载未通过完整性校验。',
  'Loading the model stalled. Check the connection and retry.': '模型加载停滞。请检查网络连接后重试。',
  'The model stopped responding; reload it to continue.': '模型停止响应；请重新加载模型以继续。',
  'This browser cannot run the inference worker (OffscreenCanvas is unavailable).':
    '此浏览器无法运行推理线程（OffscreenCanvas 不可用）。',
  'OffscreenCanvas 2D is unavailable in this browser.': '此浏览器无法使用 OffscreenCanvas 2D。',
  'The browser could not play this media.': '浏览器无法播放这段媒体。',
  "This video's codec is not supported by this browser. Try an H.264 MP4 or WebM.":
    '此浏览器不支持这段视频的编码格式。请尝试 H.264 MP4 或 WebM。',
  'This image could not be decoded.': '这张图片无法解码。',
  'Could not read the file.': '无法读取文件。',
  'Could not encode the canvas.': '无法编码画布。',
};

const ERROR_PATTERNS_ZH: ReadonlyArray<{ pattern: RegExp; text: (match: RegExpMatchArray) => string }> = [
  {
    pattern: /^Model file not found at (.+)\. Export or publish this asset first\.$/,
    text: (match) => `找不到模型文件 ${match[1]}。请先导出或发布这个资源。`,
  },
  {
    pattern: /^(.+) is not part of this build\. Compile your own \.pt in the model zoo to run it here\.$/,
    text: (match) => `${match[1]} 不在本次构建中。请在模型库添加你自己的 .pt 后再运行。`,
  },
  {
    pattern:
      /^The LiteRT inventory is missing from this build, so (.+) cannot be loaded\. Run pnpm prepare:litert and redeploy\.$/,
    text: (match) => `当前构建缺少模型清单，无法加载 ${match[1]}。请刷新页面或联系维护者。`,
  },
  {
    pattern: /^LiteRT runtime not found at (.+)\. Run pnpm prepare:litert and redeploy\.$/,
    text: () => '找不到推理运行时文件。请刷新页面或联系维护者。',
  },
  {
    pattern: /^Could not download the LiteRT runtime \((\d+)\)\.$/,
    text: (match) => `LiteRT 运行时下载失败（HTTP ${match[1]}）。`,
  },
  {
    pattern: /^Could not start LiteRT\./,
    text: () => '无法启动 LiteRT，请确认浏览器支持 WebGPU 或 WASM。',
  },
  {
    pattern: /^This graph expects (\d+)px inputs but the manifest declares (\d+)px\.$/,
    text: (match) => `这个计算图需要 ${match[1]}px 的输入，但清单声明的是 ${match[2]}px。`,
  },
  {
    pattern: /^Unsupported graph input \[(.+)\]\./,
    text: (match) => `不支持的计算图输入 [${match[1]}]。`,
  },
  { pattern: /^Failed to download model \((\d+)\)\.$/, text: (match) => `模型下载失败（HTTP ${match[1]}）。` },
  {
    pattern: /^Could not download (.+) \(network\)\.$/,
    text: (match) => `无法下载 ${match[1]}（网络错误）。`,
  },
  {
    pattern: /^Could not download (.+) \(no data received\)\.$/,
    text: (match) => `无法下载 ${match[1]}（长时间没有收到数据）。`,
  },
  {
    pattern: /^Could not download (.+) \(HTTP (\d+)\)\.$/,
    text: (match) => `无法下载 ${match[1]}（HTTP ${match[2]}）。`,
  },
  {
    pattern: /^Image request failed \((\d+)\)\.$/,
    text: (match) => `图片请求失败（HTTP ${match[1]}）。`,
  },
  {
    pattern: /^Asset chunks are incomplete \((\d+)\/(\d+) bytes\)\.$/,
    text: (match) => `模型资源分片不完整（${match[1]}/${match[2]} 字节）。`,
  },
  {
    pattern: /^This graph expects (\S+) input; this lab feeds float32 images\.$/,
    text: (match) => `这个计算图要求 ${match[1]} 输入；本实验室提供 float32 图像。`,
  },
  {
    pattern: /^This graph expects a (\d+)×(\d+) input, not a square (\d+)px one\.$/,
    text: (match) => `这个计算图需要 ${match[1]}×${match[2]} 的输入，而不是 ${match[3]}px 的正方形输入。`,
  },
  {
    pattern: /^LiteRT requested an unexpected runtime script: (.+)$/,
    text: (match) => `LiteRT 请求了未预期到的运行时脚本：${match[1]}。`,
  },
  {
    pattern:
      /^Direct \.pt loading currently supports official detection\/pose\/OBB\/segmentation\/classification\/semantic\/depth models; found (.+)\.$/,
    text: (match) => `直接加载 .pt 目前支持官方检测/姿态/OBB/分割/分类/语义分割/深度模型；实际得到的是 ${match[1]}。`,
  },
  {
    pattern:
      /^Direct \.pt loading currently supports the official 80-class detection checkpoints; found (\d+) classes\.$/,
    text: (match) => `直接加载 .pt 目前仅支持官方 80 类检测检查点；实际发现了 ${match[1]} 个类别。`,
  },
  {
    pattern:
      /^Direct \.pt loading currently supports the official pose checkpoints \(1 class, 17 keypoints\); found (\d+) classes and (\d+) keypoints\.$/,
    text: (match) =>
      `直接加载 .pt 目前仅支持官方姿态检查点（1 个类别、17 个关键点）；实际发现了 ${match[1]} 个类别、${match[2]} 个关键点。`,
  },
  {
    pattern: /^Direct \.pt loading currently supports the official 1-class depth checkpoints; found (\d+) classes\.$/,
    text: (match) => `直接加载 .pt 目前仅支持官方 1 类深度检查点；实际发现了 ${match[1]} 个类别。`,
  },
  {
    pattern: /^The checkpoint \((\d+) classes, (\d+)px\) does not match template (.+)\.$/,
    text: (match) => `检查点（${match[1]} 个类别、${match[2]}px）与模板 ${match[3]} 不匹配。`,
  },
  {
    pattern:
      /^Checkpoint tensor "(.+)" has (\d+) values but the template expects (\d+)\. This \.pt does not match the bundled architecture\.$/,
    text: (match) =>
      `检查点张量“${match[1]}”有 ${match[2]} 个值，但模板期望 ${match[3]} 个。这个 .pt 与随包架构不匹配。`,
  },
  {
    pattern: /^No graph template is bundled for (.+) \(HTTP (\d+)\)\.$/,
    text: (match) => `没有为 ${match[1]} 随包提供计算图模板（HTTP ${match[2]}）。`,
  },
  {
    pattern: /^Template (.+) is for (.+), not (.+)\.$/,
    text: (match) => `模板 ${match[1]} 用于 ${match[2]}，而不是 ${match[3]}。`,
  },
  {
    pattern: /^The stored LiteRT bytes for this model are (\d+)\/(\d+); compile it again\.$/,
    text: (match) => `这个模型保存的 LiteRT 字节为 ${match[1]}/${match[2]}；请重新编译。`,
  },
  {
    pattern: /^The \.pt checkpoint is missing weight tensor "(.+)"\.$/,
    text: (match) => `这个 .pt 缺少计算图需要的权重张量「${match[1]}」。它不是受支持的检查点。`,
  },
  {
    pattern: /^Template initializer "(.+)" was lost\.$/,
    text: (match) => `模板初始化器“${match[1]}”丢失了。`,
  },
  {
    pattern: /^Template constant "(.+)" is missing\.$/,
    text: (match) => `模板常量“${match[1]}”缺失。`,
  },
  {
    pattern: /^Template constant "(.+)" is (\d+) bytes but expects (\d+)\.$/,
    text: (match) => `模板常量“${match[1]}”为 ${match[2]} 字节，但期望 ${match[3]} 字节。`,
  },
  {
    pattern: /^Weight blob size mismatch for (.+): expected (\d+), received (\d+)\.$/,
    text: (match) => `模型 ${match[1]} 的权重数据大小不符：期望 ${match[2]}，实际收到 ${match[3]}。`,
  },
  {
    pattern: /^Could not load weight part (.+): HTTP (\d+)\.$/,
    text: (match) => `无法加载权重分片 ${match[1]}（HTTP ${match[2]}）。`,
  },
  {
    pattern: /^Could not load (.+): HTTP (\d+)\.$/,
    text: (match) => `无法加载 ${match[1]}（HTTP ${match[2]}）。`,
  },
  {
    pattern: /^Cannot read the model size from template "(.+)"\.$/,
    text: (match) => `无法从模板“${match[1]}”读取模型规模。`,
  },
  {
    pattern: /^The default preset (.+) is missing from the catalog\.$/,
    text: (match) => `默认预置模型 ${match[1]} 不在目录中。`,
  },
  {
    pattern: /^Unsupported model output \[(.+)\] for the (.+) decoder\. Expected .+$/,
    text: (match) =>
      `模型输出 [${match[1]}] 与 ${match[2]} 解码器不匹配。这不是受支持的导出模型，或模型的输出层与清单不符。`,
  },
  {
    pattern: /^The cls head was expected to return \[1, classes\]; it returned (.+)\.$/,
    text: (match) => `分类检测头应返回 [1, 类别数]，实际返回 ${match[1]}。`,
  },
  {
    pattern: /^The (.+) head was expected to return \[(.+)\]; it returned (.+)\.$/,
    text: (match) => `${match[1]} 检测头应返回 [${match[2]}]，实际返回 ${match[3]}。`,
  },
  {
    pattern: /^The seg head has (\d+) channels; expected 4 \+ classes \+ (\d+)\.$/,
    text: (match) => `分割检测头有 ${match[1]} 个通道，应为 4 + 类别数 + ${match[2]}。`,
  },
  {
    pattern: /^The semantic head was expected to return \[1, classes, H, W\]\.$/,
    text: () => '语义分割检测头应返回 [1, 类别数, H, W]。',
  },
  {
    pattern: /^The depth head was expected to return \[1, 1, H, W\]\.$/,
    text: () => '深度检测头应返回 [1, 1, H, W]。',
  },
  {
    pattern: /^The seg prototype mask is not square\.$/,
    text: () => '分割原型掩码不是正方形。',
  },
  {
    pattern: /^The semantic map is not square\.$/,
    text: () => '语义分割输出不是正方形。',
  },
  {
    pattern: /^The depth map is not square\.$/,
    text: () => '深度图不是正方形。',
  },
  {
    pattern: /^decodeTaskHead does not handle the (.+) head\.$/,
    text: (match) => `不支持 ${match[1]} 任务的检测头。`,
  },
];

/** `DOMException` is not an `Error` subclass in every engine; treat it alike. */
function diagnosticMessage(error: unknown): string | null {
  if (error instanceof Error) return error.message;
  if (typeof DOMException !== 'undefined' && error instanceof DOMException) return error.message;
  return null;
}

export function localizeError(error: unknown, language: Language): string {
  const message = diagnosticMessage(error);
  if (message === null) return pick(language, 'The action failed.', '操作失败。');
  if (language === 'en') return message;
  // Some callers localize before throwing (`pick` inside the media helpers);
  // replacing that specific sentence with the generic fallback would lose the
  // only useful detail in the message.
  if (/[\u3400-\u9fff]/.test(message)) return message;
  const known = ERROR_TEXT_ZH[message];
  if (known) return known;
  for (const entry of ERROR_PATTERNS_ZH) {
    const match = message.match(entry.pattern);
    if (match) return entry.text(match);
  }
  return '操作失败。请重试；如果反复出现，请检查文件格式和浏览器可用存储空间。（切换到英文界面可查看原始错误。）';
}

export function LanguageToggle() {
  const { language, setLanguage } = useLanguage();
  return (
    <button
      type="button"
      className="chip min-w-[46px] cursor-pointer justify-center"
      onClick={() => setLanguage(language === 'en' ? 'zh' : 'en')}
      aria-label={language === 'en' ? 'Switch to Chinese' : '切换到英文'}
      title={language === 'en' ? '切换到中文' : 'Switch to English'}
    >
      {language === 'en' ? '中文' : 'EN'}
    </button>
  );
}
