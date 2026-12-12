import { fireEvent, render, screen } from '@testing-library/react';
import { beforeEach, describe, expect, it } from 'vitest';
import { LanguageProvider, LanguageToggle, localizeError, NAV_TEXT, pick, t, useLanguage } from './i18n';
import { NAV_GROUPS, ROUTE_LABELS } from './nav';

function Probe() {
  const { language } = useLanguage();
  return (
    <span data-testid="language">
      {language}:{pick(language, 'Curriculum', '课程')}
    </span>
  );
}

beforeEach(() => localStorage.clear());

describe('i18n', () => {
  it('defaults to English and switches to Chinese', () => {
    render(
      <LanguageProvider>
        <LanguageToggle />
        <Probe />
      </LanguageProvider>,
    );
    expect(screen.getByTestId('language')).toHaveTextContent('en:Curriculum');
    fireEvent.click(screen.getByRole('button', { name: 'Switch to Chinese' }));
    expect(screen.getByTestId('language')).toHaveTextContent('zh:课程');
    expect(localStorage.getItem('yolo-lab-language')).toBe('zh');
  });

  it('uses English if no provider is present', () => {
    render(<Probe />);
    expect(screen.getByTestId('language')).toHaveTextContent('en:Curriculum');
  });
});

describe('localizeError', () => {
  it('maps a known diagnostic and never returns English prose in Chinese mode', () => {
    expect(localizeError(new Error('No model is loaded.'), 'zh')).toBe('尚未加载模型。');
    expect(localizeError(new Error('an unmapped diagnostic'), 'zh')).toBe(
      '操作失败。请重试；如果反复出现，请检查文件格式和浏览器可用存储空间。（切换到英文界面可查看原始错误。）',
    );
  });

  it('maps every .pt import and compilation failure', () => {
    const cases: [string, string][] = [
      [
        'This .pt file is too large for the browser checkpoint reader (max 512 MB).',
        '这个 .pt 文件超出了浏览器检查点读取器的上限（最大 512 MB）。',
      ],
      ['This is not a ZIP-based PyTorch .pt checkpoint.', '这不是基于 ZIP 的 PyTorch .pt 检查点。'],
      ['The .pt archive has no data.pkl.', '这个 .pt 归档中没有 data.pkl。'],
      ['The .pt top-level object is not a checkpoint dictionary.', '.pt 的顶层对象不是检查点字典。'],
      ['The .pt archive has no serialized model object.', '.pt 归档中没有序列化的模型对象。'],
      [
        'Could not identify the YOLO family and size from this .pt file. Only official Ultralytics checkpoints are supported; rename the file to its official name (for example yolo11n.pt).',
        '无法从这个 .pt 文件识别 YOLO 家族与规模。仅支持官方 Ultralytics 检查点；请将文件重命名为官方名称（例如 yolo11n.pt）。',
      ],
      ['This .pt file is corrupt or truncated.', '这个 .pt 文件已损坏或被截断。'],
      ['This .pt checkpoint is too large to compile in this browser.', '这个 .pt 检查点过大，无法在此浏览器中编译。'],
      [
        'Direct .pt loading currently supports official detection/pose/OBB/segmentation/classification/semantic/depth models; found DetectionModel.',
        '直接加载 .pt 目前支持官方检测/姿态/OBB/分割/分类/语义分割/深度模型；实际得到的是 DetectionModel。',
      ],
      [
        'Direct .pt loading currently supports the official 80-class detection checkpoints; found 5 classes.',
        '直接加载 .pt 目前仅支持官方 80 类检测检查点；实际发现了 5 个类别。',
      ],
      [
        'Direct .pt loading currently supports the official pose checkpoints (1 class, 17 keypoints); found 2 classes and 17 keypoints.',
        '直接加载 .pt 目前仅支持官方姿态检查点（1 个类别、17 个关键点）；实际发现了 2 个类别、17 个关键点。',
      ],
      [
        'Direct .pt loading currently supports the official 1-class depth checkpoints; found 3 classes.',
        '直接加载 .pt 目前仅支持官方 1 类深度检查点；实际发现了 3 个类别。',
      ],
      [
        'The checkpoint (80 classes, 640px) does not match template yolo11n.',
        '检查点（80 个类别、640px）与模板 yolo11n 不匹配。',
      ],
      [
        'Checkpoint tensor "model.0.conv.weight" has 12 values but the template expects 16. This .pt does not match the bundled architecture.',
        '检查点张量“model.0.conv.weight”有 12 个值，但模板期望 16 个。这个 .pt 与随包架构不匹配。',
      ],
      ['No graph template is bundled for yolo11n (HTTP 404).', '没有为 yolo11n 随包提供计算图模板（HTTP 404）。'],
      ['Template yolo11n is for detect, not pose.', '模板 yolo11n 用于 detect，而不是 pose。'],
      [
        'The compiled LiteRT bytes for this model are missing. Compile it again.',
        '这个模型的已编译 LiteRT 字节缺失。请重新编译。',
      ],
      [
        'The stored LiteRT bytes for this model are 12/24; compile it again.',
        '这个模型保存的 LiteRT 字节为 12/24；请重新编译。',
      ],
      ['That compiled model is no longer stored in this browser.', '那个已编译模型已不再保存在此浏览器中。'],
      [
        'Not enough storage in this browser for this compiled model. Delete a compiled model in Your models or choose a smaller checkpoint.',
        '此浏览器存储空间不足，无法保存这个已编译模型。请在“你的模型”中删除一个已编译模型，或选择更小的检查点。',
      ],
      [
        'The .pt checkpoint is missing weight tensor "model.0.conv.weight".',
        '这个 .pt 缺少计算图需要的权重张量「model.0.conv.weight」。它不是受支持的检查点。',
      ],
      ['Template initializer "model.0.conv.weight" was lost.', '模板初始化器“model.0.conv.weight”丢失了。'],
      ['Template constant "anchors" is missing.', '模板常量“anchors”缺失。'],
      ['Template constant "anchors" is 16 bytes but expects 32.', '模板常量“anchors”为 16 字节，但期望 32 字节。'],
      [
        'Weight blob size mismatch for yolo11n: expected 1024, received 512.',
        '模型 yolo11n 的权重数据大小不符：期望 1024，实际收到 512。',
      ],
      ['Unsupported engine template format.', '不支持的引擎模板格式。'],
      ['The exporter produced an empty model.', '导出器生成了空模型。'],
    ];
    for (const [message, expected] of cases) {
      expect(localizeError(new Error(message), 'zh'), message).toBe(expected);
    }
  });

  it('maps every inference, loading, download and media failure', () => {
    const cases: [string, string][] = [
      [
        'Could not load the LiteRT model inventory. Check your connection and try again.',
        '无法加载 LiteRT 模型清单。请检查网络连接后重试。',
      ],
      ['Could not download bus.jpg (HTTP 404).', '无法下载 bus.jpg（HTTP 404）。'],
      ['Could not download bus.jpg (network).', '无法下载 bus.jpg（网络错误）。'],
      ['Could not download bus.jpg (no data received).', '无法下载 bus.jpg（长时间没有收到数据）。'],
      ['The model download failed its integrity check.', '模型下载未通过完整性校验。'],
      ['Loading the model stalled. Check the connection and retry.', '模型加载停滞。请检查网络连接后重试。'],
      ['The model stopped responding; reload it to continue.', '模型停止响应；请重新加载模型以继续。'],
      ['The inference worker crashed. Reload the model to continue.', '推理线程崩溃了。请重新加载模型以继续。'],
      [
        'This browser cannot run the inference worker (OffscreenCanvas is unavailable).',
        '此浏览器无法运行推理线程（OffscreenCanvas 不可用）。',
      ],
      ['The browser could not play this media.', '浏览器无法播放这段媒体。'],
      [
        "This video's codec is not supported by this browser. Try an H.264 MP4 or WebM.",
        '此浏览器不支持这段视频的编码格式。请尝试 H.264 MP4 或 WebM。',
      ],
      ['This image could not be decoded.', '这张图片无法解码。'],
      ['Image request failed (500).', '图片请求失败（HTTP 500）。'],
      ['Asset chunks are incomplete (12/24 bytes).', '模型资源分片不完整（12/24 字节）。'],
      [
        'This graph expects float64 input; this lab feeds float32 images.',
        '这个计算图要求 float64 输入；本实验室提供 float32 图像。',
      ],
      [
        'This graph expects a 640×480 input, not a square 640px one.',
        '这个计算图需要 640×480 的输入，而不是 640px 的正方形输入。',
      ],
      [
        'LiteRT requested an unexpected runtime script: https://x.test/runtime.js',
        'LiteRT 请求了未预期到的运行时脚本：https://x.test/runtime.js。',
      ],
      ['Could not load weight part yolo11n.bin: HTTP 404.', '无法加载权重分片 yolo11n.bin（HTTP 404）。'],
      ['Cannot read the model size from template "yolo11n".', '无法从模板“yolo11n”读取模型规模。'],
    ];
    for (const [message, expected] of cases) {
      expect(localizeError(new Error(message), 'zh'), message).toBe(expected);
    }
  });

  it('maps unsupported model output and head shape diagnostics', () => {
    const cases: [string, string][] = [
      [
        'Unsupported model output [1, 8400, 6] for the yolov8 decoder. Expected [1, 84, N], [1, N, 6], or a shape the decoder declares.',
        '模型输出 [1, 8400, 6] 与 yolov8 解码器不匹配。这不是受支持的导出模型，或模型的输出层与清单不符。',
      ],
      [
        'The pose head was expected to return [1, 56, 8400]; it returned [1, 84, 8400] · [1, 32, 160, 160].',
        'pose 检测头应返回 [1, 56, 8400]，实际返回 [1, 84, 8400] · [1, 32, 160, 160]。',
      ],
      ['The seg head has 116 channels; expected 4 + classes + 32.', '分割检测头有 116 个通道，应为 4 + 类别数 + 32。'],
      [
        'The cls head was expected to return [1, classes]; it returned [1, 1000] · [1, 512].',
        '分类检测头应返回 [1, 类别数]，实际返回 [1, 1000] · [1, 512]。',
      ],
      ['The semantic head was expected to return [1, classes, H, W].', '语义分割检测头应返回 [1, 类别数, H, W]。'],
      ['The depth head was expected to return [1, 1, H, W].', '深度检测头应返回 [1, 1, H, W]。'],
      ['The seg prototype mask is not square.', '分割原型掩码不是正方形。'],
      ['The semantic map is not square.', '语义分割输出不是正方形。'],
      ['The depth map is not square.', '深度图不是正方形。'],
      ['decodeTaskHead does not handle the obb head.', '不支持 obb 任务的检测头。'],
    ];
    for (const [message, expected] of cases) {
      expect(localizeError(new Error(message), 'zh'), message).toBe(expected);
    }
  });

  it('keeps a message a caller already localized', () => {
    expect(localizeError(new Error('这张图片无法解码。'), 'zh')).toBe('这张图片无法解码。');
  });

  it('treats a DOMException like an Error', () => {
    expect(localizeError(new DOMException('The operation timed out.', 'TimeoutError'), 'zh')).toBe(
      '操作失败。请重试；如果反复出现，请检查文件格式和浏览器可用存储空间。（切换到英文界面可查看原始错误。）',
    );
    expect(localizeError(new DOMException('操作失败。', 'QuotaExceededError'), 'zh')).toBe('操作失败。');
  });

  it('returns the raw message in English mode', () => {
    expect(localizeError(new Error('No model is loaded.'), 'en')).toBe('No model is loaded.');
    expect(localizeError(new DOMException('The operation timed out.', 'TimeoutError'), 'en')).toBe(
      'The operation timed out.',
    );
    expect(localizeError('not an error', 'zh')).toBe('操作失败。');
  });
});

describe('navigation copy', () => {
  it('translates every route label and eyebrow used by the topbar', () => {
    for (const entry of ROUTE_LABELS) {
      expect(t(entry.label, 'zh'), entry.label).not.toBe(entry.label);
      expect(t(entry.eyebrow, 'zh'), entry.eyebrow).not.toBe(entry.eyebrow);
    }
    expect(t('Not found', 'zh')).not.toBe('Not found');
  });

  it('translates every rail item and group heading', () => {
    for (const group of NAV_GROUPS) {
      expect(t(group.label, 'zh'), group.label).not.toBe(group.label);
      for (const item of group.items) {
        expect(t(item.label, 'zh'), item.label).not.toBe(item.label);
      }
    }
  });

  it('keeps both locales present for every navigation entry', () => {
    for (const [key, text] of Object.entries(NAV_TEXT)) {
      expect(text.en.length, key).toBeGreaterThan(0);
      expect(text.zh.length, key).toBeGreaterThan(0);
    }
  });
});
