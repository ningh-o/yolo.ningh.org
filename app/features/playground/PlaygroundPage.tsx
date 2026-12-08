import {
  Boxes,
  Camera,
  CameraOff,
  Download,
  Film,
  Gauge,
  Image as ImageIcon,
  LayoutGrid,
  type LucideIcon,
  Mountain,
  Pause,
  PersonStanding,
  Play,
  RectangleHorizontal,
  RotateCcw,
  Scan,
  ScanEye,
  Shapes,
  Tag,
  Upload,
} from 'lucide-react';
import { type ChangeEvent, memo, useCallback, useEffect, useRef, useState } from 'react';
import { Link, useSearchParams } from 'react-router';
import { KeyValue, Sparkline } from '@/components/charts';
import { Callout, IndeterminateBar, KeyHint, PageHeader, Panel, Progress, Spinner } from '@/components/ui';
import { useCompileModel } from '@/features/zoo/use-compile-model';
import { downloadBlob } from '@/lib/download';
import type { CompiledModelMeta } from '@/lib/engine/export/local-model';
import { getCompiledModel, listCompiledModels } from '@/lib/engine/store';
import { DATA_CHANGED_EVENT, notifyDataChanged } from '@/lib/events';
import { cn } from '@/lib/format';
import { localizeError, pick, useLanguage } from '@/lib/i18n';
import { classColor, cocoLabel, isCocoLabelSet } from '@/lib/inference/coco';
import {
  formatShape,
  LITERT_TASKS,
  type LitertManifest,
  type LitertTask,
  taskForModelId,
} from '@/lib/inference/litert-assets';
import type { LoadPhase, RuntimeReport } from '@/lib/inference/protocol';
import { loadLitertManifest } from '@/lib/model-assets';
import { findPreset } from '@/lib/model-catalog';
import { taskLabel } from '@/lib/task-labels';
import type { DetectOptions, InferenceResult } from '@/lib/types';
import { IouTracker } from '@/lib/vision';
import { DetectionsPanel } from './DetectionsPanel';
import {
  engineForSelection,
  isDetectionEngine,
  type ModelSelection,
  type PlaygroundEngine,
  setEngineProgressListener,
} from './detector';
import {
  activeClassFilter,
  DEFAULT_MAX_DETECTIONS,
  DEFAULT_PRESET_ID,
  type Facing,
  FpsMeter,
  filterDetections,
  formatMs,
  isDeadEngineError,
  isLiveSource,
  keyboardCommand,
  maxDetectionsForTaskChange,
  parsePlaygroundQuery,
  resolveSelectionId,
  type SourceKind,
  shouldMirror,
  snapshotFilename,
  sourceKindForMime,
} from './lib';
import { LoadFailureNotice, ModelPicker } from './ModelPicker';
import {
  attachStream,
  attachVideoFile,
  cameraSupported,
  decodeImageFrame,
  demoSampleForTask,
  describeCaptureError,
  openCameraStream,
  releaseVideo,
  type SampleSource,
  samplesForTask,
  sampleUrl,
  stopStream,
} from './media';
import { loadRememberedModels, rememberModel, selectionRunnable } from './model-memory';
import { clearScene, type OverlayOptions, paintScene, snapshotPng } from './overlay';

interface ActiveSource {
  kind: SourceKind;
  label: string;
  width: number;
  height: number;
  /** Built-in samples are replaced on a task switch; user media is kept. */
  origin: 'sample' | 'user';
}

interface Frame {
  source: HTMLCanvasElement | HTMLVideoElement;
  width: number;
  height: number;
}

interface Controls {
  conf: number;
  iou: number;
  maxDet: number;
  hidden: Set<number>;
  tracking: boolean;
  showBoxes: boolean;
  showLabels: boolean;
  showTrackIds: boolean;
}

type LoadPhaseView = LoadPhase;

interface LoadState {
  status: 'idle' | 'loading' | 'ready' | 'error';
  phase: LoadPhaseView;
  progress: number;
  error: string | null;
}

const LOAD_LABELS: Record<LoadPhaseView, { en: string; zh: string }> = {
  runtime: { en: 'Loading LiteRT runtime', zh: '加载 LiteRT 运行时' },
  model: { en: 'Downloading model', zh: '下载模型' },
  compile: { en: 'Compiling model', zh: '编译模型' },
};

/** What the overlay draws for each task head; raw shapes stay in Performance. */
/** Short labels and glyphs for the task switcher above the samples. */
const TASK_ROW_LABELS: Record<LitertTask, { icon: LucideIcon }> = {
  detect: { icon: Scan },
  cls: { icon: Tag },
  pose: { icon: PersonStanding },
  obb: { icon: RectangleHorizontal },
  seg: { icon: Shapes },
  sem: { icon: LayoutGrid },
  depth: { icon: Mountain },
};

const TASK_HEAD_NOTES: Record<string, { en: string; zh: string }> = {
  pose: { en: 'Person boxes + 17 COCO keypoints.', zh: '人物框 + 17 个 COCO 关键点。' },
  obb: { en: 'Rotated boxes (DOTA dataset).', zh: '旋转框（DOTA 数据集）。' },
  seg: { en: 'Per-object masks, coloured by class.', zh: '按类别着色的实例掩码。' },
  cls: { en: 'No boxes — top-5 classes in the results panel.', zh: '无框 —— 前 5 个类别见结果面板。' },
  sem: { en: 'Per-pixel class map (Cityscapes colours).', zh: '逐像素类别图（Cityscapes 配色）。' },
  depth: { en: 'Relative depth: warm is near, cool is far.', zh: '相对深度：暖色近、冷色远。' },
};

const INITIAL_CONTROLS: Controls = {
  conf: 0.25,
  iou: 0.45,
  maxDet: DEFAULT_MAX_DETECTIONS,
  hidden: new Set<number>(),
  tracking: false,
  showBoxes: true,
  showLabels: true,
  showTrackIds: true,
};

/** Live inference can finish faster than React should re-render the panels. */
const UI_PUSH_INTERVAL_MS = 130;

export default function PlaygroundPage() {
  const { language } = useLanguage();
  const [searchParams] = useSearchParams();
  const searchKey = searchParams.toString();
  const [queryReady, setQueryReady] = useState(false);
  const [selection, setSelection] = useState<ModelSelection>({ kind: 'preset', id: 'yolo11n' });

  const showNotice = useCallback((message: string) => {
    setNotice(message);
    if (noticeTimerRef.current !== null) window.clearTimeout(noticeTimerRef.current);
    noticeTimerRef.current = window.setTimeout(() => setNotice(null), 3200);
  }, []);

  // Query strings are client-only for a prerendered document: start from the
  // same default the server rendered, then apply the URL after hydration. A
  // plain visit restores the last model this browser ran — after the
  // inventories load, so a deleted local model is not resurrected.
  useEffect(() => {
    const parsed = parsePlaygroundQuery(`?${searchKey}`);
    setEnginePreference(parsed.backend);
    if (parsed.model) {
      const requested = parsed.model;
      void (async () => {
        // `local:<id>` names a model this browser compiled. It only resolves if
        // the artifact is still stored, and its task decides the demo sample.
        const fromUrl = resolveSelectionId(requested);
        let task: LitertTask | null = null;
        if (fromUrl?.kind === 'preset') {
          task = taskForModelId(fromUrl.id);
        } else if (fromUrl?.kind === 'local') {
          try {
            task = (await getCompiledModel(fromUrl.id))?.task ?? null;
          } catch {
            task = null;
          }
        }
        if (!fromUrl || !task) {
          const fallback: ModelSelection = { kind: 'preset', id: DEFAULT_PRESET_ID };
          setSelection(fallback);
          rememberModel('detect', fallback);
          setQueryReady(true);
          showNotice(
            pick(
              languageRef.current,
              `Model "${requested}" was not found in this browser; showing ${DEFAULT_PRESET_ID}.`,
              `未在此浏览器中找到模型“${requested}”，已改用 ${DEFAULT_PRESET_ID}。`,
            ),
          );
          return;
        }
        setSelection(fromUrl);
        rememberModel(task, fromUrl);
        setQueryReady(true);
        // An explicit Run click is the opt-in the load effect asks for: open the
        // task's demo so the stage runs instead of waiting idle.
        if (!sourceRef.current) {
          const demo = demoSampleForTask(task);
          if (demo) void openSampleRef.current(demo);
        }
      })();
      return;
    }
    void (async () => {
      const remembered = loadRememberedModels();
      let manifest: LitertManifest | null = null;
      let compiled: CompiledModelMeta[] = [];
      try {
        [manifest, compiled] = await Promise.all([loadLitertManifest(), listCompiledModels()]);
      } catch {
        // Without the inventories nothing can be validated; the default stands.
      }
      if (remembered.last && selectionRunnable(remembered.last, manifest, compiled)) {
        setSelection(remembered.last);
      }
      setQueryReady(true);
    })();
  }, [searchKey, showNotice]);
  const [enginePreference, setEnginePreference] = useState<'auto' | 'wasm'>('auto');
  const [perfOpen, setPerfOpen] = useState(false);
  const [litert, setLitert] = useState<LitertManifest | null>(null);
  const [compiledModels, setCompiledModels] = useState<CompiledModelMeta[]>([]);
  const compileModel = useCompileModel();
  const [engine, setEngine] = useState<PlaygroundEngine | null>(null);
  const [loadState, setLoadState] = useState<LoadState>({
    status: 'idle',
    phase: 'runtime',
    progress: 0,
    error: null,
  });
  /** Bumped by Retry so the load effect re-runs the same selection. */
  const [loadNonce, setLoadNonce] = useState(0);
  const [source, setSource] = useState<ActiveSource | null>(null);
  const sourceActive = source !== null;
  const [facing, setFacing] = useState<Facing>('user');
  const [cameraReady, setCameraReady] = useState(false);
  // Probe after mount: the prerendered document always renders the camera as
  // unavailable, so calling navigator during render would break hydration.
  useEffect(() => {
    setCameraReady(cameraSupported());
  }, []);

  const [sourceError, setSourceError] = useState<string | null>(null);
  const [sourceBusy, setSourceBusy] = useState(false);
  const [dragActive, setDragActive] = useState(false);

  const [controls, setControls] = useState<Controls>(INITIAL_CONTROLS);
  const [paused, setPaused] = useState(false);
  const [result, setResult] = useState<InferenceResult | null>(null);
  const [fps, setFps] = useState(0);
  const [history, setHistory] = useState<number[]>([]);
  const [detectError, setDetectError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const hostRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const imageInputRef = useRef<HTMLInputElement | null>(null);
  const videoInputRef = useRef<HTMLInputElement | null>(null);

  const frameRef = useRef<Frame | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const objectUrlRef = useRef<string | null>(null);
  const requestIdRef = useRef(0);
  const trackerRef = useRef(new IouTracker());
  const frameIndexRef = useRef(0);
  const fpsMeterRef = useRef(new FpsMeter());
  const resultRef = useRef<InferenceResult | null>(null);
  const controlsRef = useRef(controls);
  const facingRef = useRef(facing);
  const languageRef = useRef(language);
  const pausedRef = useRef(paused);
  const epochRef = useRef(0);
  const needsRunRef = useRef(false);
  const detectErrorRef = useRef<string | null>(null);
  const lastPushRef = useRef(0);
  const noticeTimerRef = useRef<number | null>(null);
  /** Bumped whenever the canvas contents change; still frames repaint only then. */
  const paintVersionRef = useRef(0);
  /** A failed detection retries after this timestamp instead of freezing the loop. */
  const retryAtRef = useRef(0);
  /** Latest source for event handlers that bind once (visibility, deep links). */
  const sourceRef = useRef<ActiveSource | null>(null);
  /** True when the tab hid while the camera was live, so it can be resumed. */
  const cameraHiddenRef = useRef(false);
  const openSampleRef = useRef<(sample: SampleSource) => Promise<void>>(async () => undefined);
  const openImageRef = useRef<(blob: Blob, label: string) => Promise<void>>(async () => undefined);
  const startCameraRef = useRef<(facing: Facing) => Promise<void>>(async () => undefined);

  // Latest values for the animation loop, which must not restart per keystroke.
  controlsRef.current = controls;
  facingRef.current = facing;
  languageRef.current = language;
  pausedRef.current = paused;
  sourceRef.current = source;

  // A new model brings its own class list (COCO, DOTA, ImageNet, …), so a
  // hidden-class set from the previous one must not leak into its filter.
  // biome-ignore lint/correctness/useExhaustiveDependencies: reset on engine identity only
  useEffect(() => {
    setControls((current) => (current.hidden.size === 0 ? current : { ...current, hidden: new Set<number>() }));
  }, [engine]);

  const updateControls = useCallback((patch: Partial<Controls>) => {
    paintVersionRef.current += 1;
    retryAtRef.current = 0;
    setControls((current) => ({ ...current, ...patch }));
    needsRunRef.current = true;
    if (detectErrorRef.current) {
      detectErrorRef.current = null;
      setDetectError(null);
    }
  }, []);

  const applyHidden = useCallback((hidden: Set<number>) => updateControls({ hidden }), [updateControls]);

  const refreshInventory = useCallback(() => {
    void listCompiledModels()
      .then(setCompiledModels)
      .catch(() => setCompiledModels([]));
  }, []);

  useEffect(() => {
    void loadLitertManifest().then(setLitert);
    refreshInventory();
    window.addEventListener(DATA_CHANGED_EVENT, refreshInventory);
    return () => window.removeEventListener(DATA_CHANGED_EVENT, refreshInventory);
  }, [refreshInventory]);

  /** Drop the inferred frame, tracker state and frame-rate history. */
  const clearResult = useCallback(() => {
    resultRef.current = null;
    setResult(null);
    fpsMeterRef.current.reset();
    setFps(0);
    setHistory([]);
    trackerRef.current.reset();
    frameIndexRef.current = 0;
    lastPushRef.current = 0;
    paintVersionRef.current += 1;
  }, []);

  /**
   * A source that failed to open may leave the previous frame painted on the
   * canvas with no source behind it. Clear the stage and remember why.
   */
  const failSource = useCallback((message: string) => {
    setSourceError(message);
    const canvas = canvasRef.current;
    if (canvas) clearScene(canvas);
  }, []);

  // Loads are shared per selection in `detector.ts`: React StrictMode mounts
  // this page twice in development and the inference worker must not receive
  // two `init` requests for one model.
  // biome-ignore lint/correctness/useExhaustiveDependencies: loadNonce is the Retry trigger, not a value read here
  useEffect(() => {
    if (!queryReady) return;
    const preset = selection.kind === 'preset' ? findPreset(selection.id) : undefined;
    if (preset && preset.size !== 'n' && preset.size !== 's') {
      // m/l/x are user-supplied. Do not request a file that this build does not
      // ship; the picker shows the upload instructions instead.
      setEngine(null);
      setLoadState({ status: 'idle', phase: 'runtime', progress: 0, error: null });
      return;
    }
    // Do not compile the LiteRT runtime and download a graph just because
    // someone opened the page. The first real source opts in.
    if (!sourceActive) {
      // Stopping the source mid-load must not leave a spinner running forever.
      setLoadState((current) =>
        current.status === 'loading' ? { status: 'idle', phase: 'runtime', progress: 0, error: null } : current,
      );
      return;
    }
    let cancelled = false;
    setEngine(null);
    setLoadState({
      status: 'loading',
      phase: 'runtime',
      progress: 0,
      error: null,
    });
    epochRef.current += 1;
    needsRunRef.current = true;
    clearResult();

    setEngineProgressListener((progress) => {
      if (cancelled) return;
      const ratio = progress.total > 0 ? progress.loaded / progress.total : 0;
      setLoadState({ status: 'loading', phase: progress.phase, progress: ratio, error: null });
    });

    // Read the language through a ref: switching it must not reload the model.
    engineForSelection(selection, languageRef.current, enginePreference).then(
      (loaded) => {
        if (cancelled) return;
        setEngine(loaded);
        setLoadState({ status: 'ready', phase: 'compile', progress: 1, error: null });
        needsRunRef.current = true;
        detectErrorRef.current = null;
        setDetectError(null);
        // The worker retries a manifest fetch that failed earlier; adopt the
        // recovered inventory so preset sizes and availability stop showing "…".
        void loadLitertManifest().then((manifest) => {
          if (!cancelled && manifest) setLitert(manifest);
        });
      },
      (error: unknown) => {
        if (cancelled) return;
        setLoadState({
          status: 'error',
          phase: 'runtime',
          progress: 0,
          error: error instanceof Error ? error.message : String(error),
        });
      },
    );

    return () => {
      cancelled = true;
      setEngineProgressListener(null);
    };
    // `litert` is deliberately absent: the manifest resolving must not tear
    // down an in-flight load and wipe the detections it is about to produce.
  }, [selection, clearResult, queryReady, sourceActive, enginePreference, loadNonce]);

  // One animation loop paints every frame and keeps at most one inference in
  // flight, so a slow model throttles itself instead of queueing frames.
  useEffect(() => {
    if (!source) return;
    const frame = frameRef.current;
    const canvas = canvasRef.current;
    if (!frame || !canvas) return;

    let cancelled = false;
    let inflight = false;
    let raf = 0;

    // Chinese COCO names are display-only; every other head keeps its own
    // checkpoint vocabulary (ImageNet, DOTA, Cityscapes). Cached per language:
    // a live source paints many frames between language switches.
    let labelCacheLanguage: string | null = null;
    let labelCache: readonly string[] | undefined;
    const overlayClassLabels = (): readonly string[] | undefined => {
      if (labelCacheLanguage === languageRef.current) return labelCache;
      labelCacheLanguage = languageRef.current;
      labelCache =
        languageRef.current === 'zh' && engine && isCocoLabelSet(engine.labels)
          ? engine.labels.map((_, index) => cocoLabel(index, 'zh'))
          : undefined;
      return labelCache;
    };

    const overlayOptions = (): OverlayOptions => {
      const current = controlsRef.current;
      return {
        mirrored: shouldMirror(source.kind, facingRef.current),
        showBoxes: current.showBoxes,
        showLabels: current.showLabels,
        showTrackIds: current.showTrackIds && current.tracking,
        classLabels: overlayClassLabels(),
      };
    };

    const visibleDetections = (): InferenceResult['detections'] => {
      const detections = resultRef.current?.detections;
      if (!detections) return [];
      return filterDetections(detections, controlsRef.current.hidden);
    };

    const paint = () => {
      const scale = canvas.clientWidth > 0 ? canvas.width / canvas.clientWidth : 1;
      paintScene(
        canvas,
        frame.source,
        frame.width,
        frame.height,
        visibleDetections(),
        overlayOptions(),
        scale,
        resultRef.current?.extras,
      );
    };

    const detectOptions = (): Partial<DetectOptions> | null => {
      if (!engine) return null;
      const current = controlsRef.current;
      const classes = activeClassFilter(engine.labels.length, current.hidden);
      if (classes !== null && classes.length === 0) return null;
      return {
        conf: current.conf,
        iou: current.iou,
        maxDet: current.maxDet,
        ...(classes ? { classes } : {}),
      };
    };

    const applyResult = (detected: InferenceResult, now: number) => {
      const current = controlsRef.current;
      const detections = current.tracking
        ? trackerRef.current.update(detected.detections, frameIndexRef.current++)
        : detected.detections;
      const next: InferenceResult = { ...detected, detections };
      resultRef.current = next;
      paintVersionRef.current += 1;
      fpsMeterRef.current.record(now);
      const live = isLiveSource(source.kind);
      if (!live || now - lastPushRef.current >= UI_PUSH_INTERVAL_MS) {
        lastPushRef.current = now;
        const rate = fpsMeterRef.current.fps(now);
        setResult(next);
        setFps(rate);
        setHistory((values) => [...values.slice(-47), rate]);
      }
    };

    const runDetection = () => {
      if (cancelled || inflight || pausedRef.current) return;
      // A failed frame retries after a short backoff; a permanent guard would
      // freeze the loop until the user touched a control.
      if (detectErrorRef.current && performance.now() < retryAtRef.current) return;
      if (!engine) return;
      const live = isLiveSource(source.kind);
      if (!live && !needsRunRef.current) return;
      const options = detectOptions();
      if (options === null) {
        needsRunRef.current = false;
        if (resultRef.current) {
          resultRef.current = null;
          setResult(null);
          paintVersionRef.current += 1;
        }
        return;
      }
      needsRunRef.current = live;
      inflight = true;
      const epoch = epochRef.current;
      engine
        .detect(frame.source, options)
        .then((detected) => {
          if (cancelled || epoch !== epochRef.current) return;
          if (detectErrorRef.current) {
            detectErrorRef.current = null;
            setDetectError(null);
          }
          retryAtRef.current = 0;
          applyResult(detected, performance.now());
        })
        .catch((error: unknown) => {
          if (cancelled || epoch !== epochRef.current) return;
          const message = error instanceof Error ? error.message : String(error);
          detectErrorRef.current = message;
          setDetectError(message);
          if (isDeadEngineError(message)) {
            // The worker is gone (crash, silence, or no resident model). Retrying
            // the same frame can never succeed; surface it as a load failure with
            // a Reload model action and drop the engine so the loop stops.
            retryAtRef.current = 0;
            resultRef.current = null;
            setResult(null);
            paintVersionRef.current += 1;
            setEngine(null);
            setLoadState({ status: 'error', phase: 'runtime', progress: 0, error: message });
            return;
          }
          retryAtRef.current = performance.now() + 1500;
          if (!isLiveSource(source.kind)) needsRunRef.current = true;
        })
        .finally(() => {
          inflight = false;
        });
    };

    let paintedVersion = -1;
    const loop = () => {
      if (cancelled) return;
      // A still image only repaints when its pixels or the overlay changed;
      // re-drawing an unchanged photo at 60 fps burns CPU for nothing.
      const version = paintVersionRef.current;
      if (isLiveSource(source.kind) || version !== paintedVersion) {
        paint();
        paintedVersion = version;
      }
      runDetection();
      raf = requestAnimationFrame(loop);
    };
    loop();

    return () => {
      cancelled = true;
      cancelAnimationFrame(raf);
    };
  }, [source, engine]);

  // Device-pixel-accurate backing store: resize the canvas with the host and
  // whenever the display density changes (moving the window between screens).
  // The source is a trigger: a new source can change the host's size.
  // biome-ignore lint/correctness/useExhaustiveDependencies: the source is a resize trigger
  useEffect(() => {
    const host = hostRef.current;
    const canvas = canvasRef.current;
    if (!host || !canvas) return;
    const apply = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
      const width = Math.max(1, Math.round(host.clientWidth * dpr));
      const height = Math.max(1, Math.round(host.clientHeight * dpr));
      if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
        paintVersionRef.current += 1;
      }
    };
    apply();
    if (typeof ResizeObserver === 'undefined') {
      window.addEventListener('resize', apply);
      return () => window.removeEventListener('resize', apply);
    }
    const observer = new ResizeObserver(apply);
    observer.observe(host);
    return () => observer.disconnect();
  }, [source]);

  /** Detach video, camera and object URLs in one place. */
  const releaseSource = useCallback(() => {
    releaseVideo(videoRef.current);
    stopStream(streamRef.current);
    streamRef.current = null;
    if (objectUrlRef.current) {
      URL.revokeObjectURL(objectUrlRef.current);
      objectUrlRef.current = null;
    }
    frameRef.current = null;
    epochRef.current += 1;
    setSource(null);
    clearResult();
  }, [clearResult]);

  const commitSource = useCallback(
    (next: ActiveSource, frame: Frame) => {
      frameRef.current = frame;
      epochRef.current += 1;
      needsRunRef.current = true;
      detectErrorRef.current = null;
      retryAtRef.current = 0;
      setDetectError(null);
      setPaused(false);
      clearResult();
      setSource(next);
    },
    [clearResult],
  );

  function taskForSelection(selection: ModelSelection): LitertTask {
    return selection.kind === 'preset'
      ? (litert?.models.find((model) => model.id === selection.id)?.task ?? taskForModelId(selection.id))
      : (compiledModels.find((model) => model.id === selection.id)?.task ?? 'detect');
  }

  // A task switch swaps the built-in sample for one the new head suits; the
  // user's own upload, video or camera stays untouched.
  function selectModel(next: ModelSelection, knownTask?: LitertTask) {
    // A freshly compiled model is not in `compiledModels` yet; its metadata
    // already names the task, so do not fall back to the detect demo.
    const nextTask = knownTask ?? taskForSelection(next);
    const changedTask = nextTask !== taskForSelection(selection);
    setSelection(next);
    // Every selection becomes the task's remembered default for next time.
    rememberModel(nextTask, next);
    if (source?.origin === 'user') return;
    if (source && !changedTask) return;
    const demo = demoSampleForTask(nextTask);
    if (demo && demo.label !== source?.label) void openSample(demo);
  }

  // Task switcher above the samples: one chip per task this build ships. The
  // chip also filters the model picker — with a task active each family tab
  // lists that family's models for the task; the detect presets come back
  // with the detect chip.
  const taskChoices = LITERT_TASKS.map((task) => ({
    task,
    ids: (litert?.models ?? []).filter((model) => model.task === task).map((model) => model.id),
  })).filter((choice) => choice.ids.length > 0);

  // The chip row follows the selection, not the loaded engine: the highlight
  // moves on click, while the engine still warms up in the background.
  const selectedTask: LitertTask = taskForSelection(selection);
  const previousTaskRef = useRef<LitertTask>(selectedTask);

  // OBB's aerial demo needs a lower default cap to remain legible. Only an
  // untouched default is carried across tasks; a non-default slider value survives.
  useEffect(() => {
    const previousTask = previousTaskRef.current;
    if (previousTask === selectedTask) return;
    previousTaskRef.current = selectedTask;
    const maxDet = maxDetectionsForTaskChange(controlsRef.current.maxDet, previousTask, selectedTask);
    if (maxDet !== controlsRef.current.maxDet) updateControls({ maxDet });
  }, [selectedTask, updateControls]);

  function selectTask(choice: { task: LitertTask; ids: string[] }) {
    if (choice.task === selectedTask) return;
    // Each task chip remembers its last model; it stays the default until it
    // can no longer run in this browser.
    const remembered = loadRememberedModels().perTask[choice.task];
    if (remembered && selectionRunnable(remembered, litert, compiledModels)) {
      selectModel(remembered);
      return;
    }
    if (choice.task === 'detect') {
      selectModel({ kind: 'preset', id: DEFAULT_PRESET_ID });
      return;
    }
    // Prefer the family already selected, then the newest family bundling it.
    const family = ['yolo26', 'yolo11', 'yolov8', 'yolov5'].find((prefix) => selection.id.startsWith(prefix));
    const target = choice.ids.find((id) => family && id.startsWith(family)) ?? choice.ids[choice.ids.length - 1];
    if (target) selectModel({ kind: 'preset', id: target });
  }

  async function openSample(sample: SampleSource) {
    const requestId = ++requestIdRef.current;
    releaseSource();
    setSourceBusy(true);
    setSourceError(null);
    try {
      const response = await fetch(sampleUrl(sample));
      if (!response.ok) {
        throw new Error(
          pick(
            language,
            `The sample image could not be fetched (${response.status}).`,
            `示例图片获取失败（${response.status}）。`,
          ),
        );
      }
      const canvas = await decodeImageFrame(await response.blob(), language);
      if (requestId !== requestIdRef.current) return;
      commitSource(
        { kind: 'image', label: sample.label, width: canvas.width, height: canvas.height, origin: 'sample' },
        { source: canvas, width: canvas.width, height: canvas.height },
      );
    } catch (error) {
      if (requestId !== requestIdRef.current) return;
      failSource(
        error instanceof Error ? error.message : pick(language, 'The sample could not be loaded.', '示例无法加载。'),
      );
    } finally {
      if (requestId === requestIdRef.current) setSourceBusy(false);
    }
  }

  async function openImageBlob(blob: Blob, label: string) {
    const requestId = ++requestIdRef.current;
    releaseSource();
    setSourceBusy(true);
    setSourceError(null);
    try {
      const canvas = await decodeImageFrame(blob, language);
      if (requestId !== requestIdRef.current) return;
      commitSource(
        { kind: 'image', label, width: canvas.width, height: canvas.height, origin: 'user' },
        { source: canvas, width: canvas.width, height: canvas.height },
      );
    } catch (error) {
      if (requestId !== requestIdRef.current) return;
      failSource(
        error instanceof Error
          ? error.message
          : pick(language, 'This image could not be decoded.', '这张图片无法解码。'),
      );
    } finally {
      if (requestId === requestIdRef.current) setSourceBusy(false);
    }
  }

  async function openVideoFile(file: File) {
    const requestId = ++requestIdRef.current;
    releaseSource();
    const video = videoRef.current;
    if (!video) return;
    setSourceBusy(true);
    setSourceError(null);
    const url = URL.createObjectURL(file);
    objectUrlRef.current = url;
    try {
      await attachVideoFile(video, url, language);
      if (requestId !== requestIdRef.current) {
        // Only detach the element if this request still owns it; a newer
        // source may already have attached its own stream.
        if (video.src === url) releaseVideo(video);
        if (objectUrlRef.current === url) {
          URL.revokeObjectURL(url);
          objectUrlRef.current = null;
        }
        return;
      }
      if (video.videoWidth === 0 || video.videoHeight === 0) {
        throw new Error(pick(language, 'This video has no decodable frames.', '这个视频没有可解码的帧。'));
      }
      commitSource(
        { kind: 'video', label: file.name, width: video.videoWidth, height: video.videoHeight, origin: 'user' },
        { source: video, width: video.videoWidth, height: video.videoHeight },
      );
    } catch (error) {
      if (requestId !== requestIdRef.current) return;
      releaseVideo(video);
      failSource(
        error instanceof Error
          ? error.message
          : pick(language, 'This video file could not be played.', '这个视频文件无法播放。'),
      );
    } finally {
      if (requestId === requestIdRef.current) setSourceBusy(false);
    }
  }

  async function startCamera(targetFacing: Facing) {
    const requestId = ++requestIdRef.current;
    releaseSource();
    const video = videoRef.current;
    if (!video) return;
    setSourceBusy(true);
    setSourceError(null);
    try {
      const stream = await openCameraStream(targetFacing, language);
      if (requestId !== requestIdRef.current) {
        stopStream(stream);
        return;
      }
      streamRef.current = stream;
      await attachStream(video, stream, language);
      if (requestId !== requestIdRef.current) {
        // The element may have been detached while the stream was starting;
        // stop its tracks instead of leaving the camera indicator on. Only
        // release the element when this stream is still the one attached.
        stopStream(stream);
        if (video.srcObject === stream) releaseVideo(video);
        return;
      }
      if (video.videoWidth === 0 || video.videoHeight === 0) {
        throw new Error(
          pick(language, 'The camera started but delivered no frames.', '摄像头已启动，但没有输出任何帧。'),
        );
      }
      setFacing(targetFacing);
      commitSource(
        {
          kind: 'webcam',
          label: pick(
            language,
            targetFacing === 'user' ? 'Front camera' : 'Rear camera',
            targetFacing === 'user' ? '前置摄像头' : '后置摄像头',
          ),
          width: video.videoWidth,
          height: video.videoHeight,
          origin: 'user',
        },
        { source: video, width: video.videoWidth, height: video.videoHeight },
      );
    } catch (error) {
      if (requestId !== requestIdRef.current) return;
      stopStream(streamRef.current);
      streamRef.current = null;
      failSource(describeCaptureError(error, language));
    } finally {
      if (requestId === requestIdRef.current) setSourceBusy(false);
    }
  }

  function stopSource() {
    requestIdRef.current += 1;
    releaseSource();
    setSourceError(null);
    setSourceBusy(false);
  }

  function onImageFile(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (!file) return;
    if (!file.type.startsWith('image/')) {
      // Stop a live camera or video before showing the rejection; otherwise the
      // previous stream keeps rendering under the error overlay.
      releaseSource();
      failSource(
        pick(
          language,
          'That file is not an image. Choose a PNG, JPEG or WebP file.',
          '该文件不是图片。请选择 PNG、JPEG 或 WebP 文件。',
        ),
      );
      return;
    }
    void openImageBlob(file, file.name);
  }

  function onVideoFile(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (!file) return;
    if (!file.type.startsWith('video/')) {
      // Release the previous source for the same reason as the image branch.
      releaseSource();
      failSource(
        pick(
          language,
          'That file is not a video. Choose an MP4, WebM or Ogg file.',
          '该文件不是视频。请选择 MP4、WebM 或 Ogg 文件。',
        ),
      );
      return;
    }
    void openVideoFile(file);
  }

  /** Drag-and-drop and paste reuse the upload paths, keyed by MIME type. */
  function handleDroppedFile(file: File) {
    const kind = sourceKindForMime(file.type);
    if (kind === 'image') void openImageBlob(file, file.name);
    else if (kind === 'video') void openVideoFile(file);
    else {
      // An unsupported drop is a failure like a wrong file-picker choice: stop
      // the previous source and explain it instead of silently doing nothing.
      releaseSource();
      failSource(
        pick(
          language,
          'That file is not an image or a video. Choose a PNG, JPEG, WebP, MP4, WebM or Ogg file.',
          '该文件不是图片或视频。请选择 PNG、JPEG、WebP、MP4、WebM 或 Ogg 文件。',
        ),
      );
    }
  }

  // Handlers that bind once (paste, visibility) read the latest helpers here.
  openSampleRef.current = openSample;
  openImageRef.current = openImageBlob;
  startCameraRef.current = startCamera;

  /** Retry the current selection and, on a dead engine, load it from scratch. */
  function retryLoad() {
    detectErrorRef.current = null;
    setDetectError(null);
    retryAtRef.current = 0;
    setLoadState({ status: 'idle', phase: 'runtime', progress: 0, error: null });
    setLoadNonce((value) => value + 1);
    if (!sourceRef.current) {
      const demo = demoSampleForTask(taskForSelection(selection));
      if (demo) void openSample(demo);
    }
  }

  // Pasted images go through the same decode path as the file picker. Text
  // fields keep their own paste behaviour.
  useEffect(() => {
    const onPaste = (event: ClipboardEvent) => {
      const target = event.target as HTMLElement | null;
      if (target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.isContentEditable)) return;
      const items = event.clipboardData?.items;
      if (!items) return;
      for (const item of items) {
        if (item.kind !== 'file') continue;
        const file = item.getAsFile();
        if (!file?.type.startsWith('image/')) continue;
        event.preventDefault();
        void openImageRef.current(file, file.name || pick(languageRef.current, 'pasted image', '粘贴的图片'));
        return;
      }
    };
    window.addEventListener('paste', onPaste);
    return () => window.removeEventListener('paste', onPaste);
  }, []);

  // requestAnimationFrame already stops in a hidden tab, but the camera tracks
  // stay live (recording indicator on). Stop them and resume on return.
  useEffect(() => {
    const onVisibility = () => {
      if (document.visibilityState === 'hidden') {
        if (sourceRef.current?.kind !== 'webcam') return;
        cameraHiddenRef.current = true;
        stopStream(streamRef.current);
        streamRef.current = null;
        videoRef.current?.pause();
        return;
      }
      if (!cameraHiddenRef.current) return;
      cameraHiddenRef.current = false;
      if (sourceRef.current?.kind === 'webcam') void startCameraRef.current(facingRef.current);
    };
    document.addEventListener('visibilitychange', onVisibility);
    return () => document.removeEventListener('visibilitychange', onVisibility);
  }, []);

  function togglePause(): boolean {
    if (!source) return false;
    const next = !paused;
    setPaused(next);
    const video = videoRef.current;
    if (isLiveSource(source.kind) && video) {
      if (next) video.pause();
      else void video.play().catch(() => undefined);
    }
    if (!next) {
      needsRunRef.current = true;
      detectErrorRef.current = null;
      retryAtRef.current = 0;
      setDetectError(null);
    }
    return true;
  }

  function resetRun(): boolean {
    clearResult();
    needsRunRef.current = true;
    detectErrorRef.current = null;
    retryAtRef.current = 0;
    setDetectError(null);
    const video = videoRef.current;
    if (source?.kind === 'video' && video) {
      try {
        video.currentTime = 0;
      } catch {
        // Seeking before the first frame is a no-op; the loop picks it up later.
      }
      if (!paused) void video.play().catch(() => undefined);
    }
    return true;
  }

  function snapshot(): boolean {
    const frame = frameRef.current;
    if (!frame) {
      showNotice(pick(language, 'Open a source before saving a snapshot.', '请先打开一个来源，再保存截图。'));
      return true;
    }
    const detections = filterDetections(resultRef.current?.detections ?? [], controls.hidden);
    void snapshotPng(
      frame.source,
      frame.width,
      frame.height,
      detections,
      {
        mirrored: shouldMirror(source?.kind ?? null, facing),
        showBoxes: controls.showBoxes,
        showLabels: controls.showLabels,
        showTrackIds: controls.showTrackIds && controls.tracking,
        classLabels:
          language === 'zh' && isCocoLabelSet(labels)
            ? labels.map((_, index) => cocoLabel(index, language))
            : undefined,
      },
      resultRef.current?.extras,
    )
      .then((blob) => {
        downloadBlob(blob, snapshotFilename(Date.now()));
        showNotice(pick(language, 'PNG with detections saved.', '已保存带检测框的 PNG。'));
      })
      .catch(() => showNotice(pick(language, 'The snapshot could not be rendered.', '截图渲染失败。')));
    return true;
  }

  // Keyboard shortcuts bind once; the handlers are read through a ref so the
  // listener never captures stale state.
  const actionsRef = useRef({ togglePause, resetRun, snapshot });
  actionsRef.current = { togglePause, resetRun, snapshot };
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const command = keyboardCommand(event);
      if (!command) return;
      const handled =
        command === 'toggle-pause'
          ? actionsRef.current.togglePause()
          : command === 'reset'
            ? actionsRef.current.resetRun()
            : actionsRef.current.snapshot();
      // Space belongs to the page when there is nothing to pause.
      if (handled) event.preventDefault();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  useEffect(() => {
    return () => {
      // Invalidate an in-flight source open: a late getUserMedia resolution
      // must not attach a stream to a detached element (the camera would stay
      // live with nobody left to stop it).
      requestIdRef.current += 1;
      releaseVideo(videoRef.current);
      stopStream(streamRef.current);
      streamRef.current = null;
      if (objectUrlRef.current) URL.revokeObjectURL(objectUrlRef.current);
      if (noticeTimerRef.current !== null) window.clearTimeout(noticeTimerRef.current);
    };
  }, []);

  // A language switch changes canvas labels too; a still image must repaint
  // once even though its pixels did not. Live sources repaint every frame.
  // biome-ignore lint/correctness/useExhaustiveDependencies: language is the repaint trigger, not a value read here
  useEffect(() => {
    paintVersionRef.current += 1;
  }, [language]);

  const live = source ? isLiveSource(source.kind) : false;
  const backend = result?.backend ?? engine?.backend ?? null;
  const report: RuntimeReport | null = engine?.report ?? null;
  const detectionEngine = isDetectionEngine(engine);
  /** Heads whose detections are box-shaped (keypoints / obb / mask attached). */
  const boxedEngine = detectionEngine || engine?.task === 'pose' || engine?.task === 'obb' || engine?.task === 'seg';
  const outputSummary = report ? report.outputs.map((output) => formatShape(output.dims)).join(' · ') : '';
  const detections = result ? filterDetections(result.detections, controls.hidden) : [];
  const labels = engine?.labels ?? [];
  const displayLabels =
    language === 'zh' && isCocoLabelSet(labels) ? labels.map((_, index) => cocoLabel(index, language)) : labels;
  const allHidden = labels.length > 0 && controls.hidden.size >= labels.length;
  const deadEngine = loadState.status === 'error' && isDeadEngineError(loadState.error ?? '');
  const mirrored = shouldMirror(source?.kind ?? null, facing);
  const aspect = source ? `${source.width} / ${source.height}` : '16 / 9';

  return (
    <>
      <PageHeader
        eyebrow={pick(language, 'Real-time inference', '实时推理')}
        title={pick(language, 'Playground', '推理台')}
        description={pick(
          language,
          'Inference runs entirely in this tab — nothing is uploaded.',
          '推理全部在当前标签页内完成，不上传任何数据。',
        )}
        actions={
          <>
            {engine && <span className="chip">{engine.name}</span>}
            <Link to="/zoo" className="btn btn-sm">
              <Boxes size={11} /> {pick(language, 'Model zoo', '模型库')}
            </Link>
          </>
        }
      />

      <div className="grid grid-cols-[minmax(0,1fr)] gap-4 xl:grid-cols-[minmax(0,1fr)_364px]">
        <div className="min-w-0 space-y-4">
          <Panel padded={false}>
            <div className="flex flex-wrap items-center gap-1.5 border-b border-[var(--color-line-soft)] px-4 py-2.5">
              <span className="eyebrow mr-1">{pick(language, 'Task', '任务')}</span>
              {taskChoices.map((choice) => {
                const active = selectedTask === choice.task;
                const Icon = TASK_ROW_LABELS[choice.task].icon;
                return (
                  <button
                    key={choice.task}
                    type="button"
                    aria-pressed={active}
                    onClick={() => selectTask(choice)}
                    className={cn(
                      'chip cursor-pointer transition-colors',
                      active
                        ? 'chip-signal'
                        : 'text-[var(--color-muted)] hover:border-[var(--color-line)] hover:text-[var(--color-text)]',
                    )}
                  >
                    <Icon size={11} className={choice.task === 'obb' ? '-rotate-12' : undefined} />
                    {taskLabel(choice.task, language)}
                  </button>
                );
              })}
            </div>
            <div className="flex items-center gap-2 border-b border-[var(--color-line-soft)] px-4 py-2.5">
              <span className="eyebrow shrink-0">{pick(language, 'Samples', '示例')}</span>
              <div className="scroll-thin -mx-1 flex min-w-0 flex-1 items-center gap-2 overflow-x-auto px-1 pb-0.5">
                {samplesForTask(selectedTask).map((sample) => {
                  const activeSample = source?.label === sample.label;
                  return (
                    <button
                      key={sample.id}
                      type="button"
                      aria-pressed={activeSample}
                      title={pick(language, sample.hint.en, sample.hint.zh)}
                      onClick={() => void openSample(sample)}
                      className={cn(
                        'group flex shrink-0 items-center gap-2 rounded-[5px] border p-0.5 pr-2.5 transition-colors',
                        activeSample
                          ? 'border-[var(--color-signal)] bg-[rgba(200,255,77,0.06)]'
                          : 'border-[var(--color-line-soft)] hover:border-[var(--color-line)] hover:bg-white/[0.03]',
                      )}
                    >
                      <img
                        src={sampleUrl(sample)}
                        alt=""
                        className="h-8 w-12 rounded-[3px] border border-[var(--color-line-soft)] object-cover"
                      />
                      <span className="mono text-[10.5px] text-[var(--color-muted)] group-hover:text-[var(--color-text)]">
                        {sample.label}
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>
            <div className="flex flex-wrap items-center gap-2 px-4 py-2.5">
              <span className="eyebrow mr-1">{pick(language, 'Your media', '你的素材')}</span>
              <button type="button" className="btn btn-sm" onClick={() => imageInputRef.current?.click()}>
                <Upload size={11} /> {pick(language, 'Image', '图片')}
              </button>
              <button type="button" className="btn btn-sm" onClick={() => videoInputRef.current?.click()}>
                <Film size={11} /> {pick(language, 'Video', '视频')}
              </button>
              {source?.kind === 'webcam' ? (
                <>
                  <span className="eyebrow mx-1">{pick(language, 'Camera', '摄像头')}</span>
                  <button
                    type="button"
                    className={cn('chip', facing === 'user' && 'chip-signal')}
                    aria-pressed={facing === 'user'}
                    onClick={() => void startCamera('user')}
                  >
                    {pick(language, 'Front', '前置')}
                  </button>
                  <button
                    type="button"
                    className={cn('chip', facing === 'environment' && 'chip-signal')}
                    aria-pressed={facing === 'environment'}
                    onClick={() => void startCamera('environment')}
                  >
                    {pick(language, 'Rear', '后置')}
                  </button>
                  <button type="button" className="chip" onClick={stopSource}>
                    <CameraOff size={10} /> {pick(language, 'Stop', '停止')}
                  </button>
                </>
              ) : (
                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={!cameraReady}
                  title={pick(
                    language,
                    cameraReady ? 'Use the camera' : 'Camera capture needs HTTPS or localhost',
                    cameraReady ? '使用摄像头' : '摄像头采集需要 HTTPS 或 localhost',
                  )}
                  onClick={() => void startCamera(facing)}
                >
                  <Camera size={11} /> {pick(language, 'Camera', '摄像头')}
                </button>
              )}
              <span className="ml-auto">
                {sourceBusy && <Spinner label={pick(language, 'preparing source', '正在准备素材')} />}
              </span>
            </div>

            <div className="border-t border-[var(--color-line-soft)] p-3">
              <div
                ref={hostRef}
                role="group"
                aria-label={pick(language, 'Image and video stage', '图片与视频舞台')}
                className={cn(
                  'canvas-host canvas-stage relative mx-auto w-full max-h-[70vh]',
                  dragActive && 'outline outline-2 -outline-offset-2 outline-[var(--color-signal)]',
                )}
                style={{ aspectRatio: aspect }}
                onDragOver={(event) => {
                  event.preventDefault();
                  if (!dragActive) setDragActive(true);
                }}
                onDragLeave={() => setDragActive(false)}
                onDrop={(event) => {
                  event.preventDefault();
                  setDragActive(false);
                  const file = event.dataTransfer.files?.[0];
                  if (file) handleDroppedFile(file);
                }}
              >
                <div className="canvas-surface">
                  <canvas ref={canvasRef} className="absolute inset-0 h-full w-full" />
                  <video
                    ref={videoRef}
                    muted
                    playsInline
                    preload="auto"
                    className="pointer-events-none absolute inset-0 h-full w-full opacity-0"
                  />

                  {source && (
                    <span className="overlay-chip absolute left-3 top-3 max-w-[70%]">
                      {source.kind === 'webcam' ? (
                        <Camera size={10} />
                      ) : source.kind === 'video' ? (
                        <Film size={10} />
                      ) : (
                        <ImageIcon size={10} />
                      )}
                      <span className="truncate">{source.label}</span>
                      {mirrored && (
                        <span className="text-[var(--color-dim)]">{pick(language, 'mirrored', '镜像')}</span>
                      )}
                    </span>
                  )}

                  {source && (
                    <span className="absolute bottom-3 right-3 flex items-center gap-1.5">
                      <button
                        type="button"
                        className="overlay-chip"
                        onClick={togglePause}
                        title={pick(
                          language,
                          paused ? 'Resume (space)' : 'Pause (space)',
                          paused ? '继续（空格）' : '暂停（空格）',
                        )}
                      >
                        {paused ? <Play size={10} /> : <Pause size={10} />}
                        {paused ? pick(language, 'Resume', '继续') : pick(language, 'Pause', '暂停')}
                      </button>
                      <button
                        type="button"
                        className="overlay-chip"
                        onClick={resetRun}
                        title={pick(language, 'Reset the run (r)', '重置本次运行（R）')}
                      >
                        <RotateCcw size={10} /> {pick(language, 'Reset', '重置')}
                      </button>
                      <button
                        type="button"
                        className="overlay-chip"
                        onClick={snapshot}
                        title={pick(language, 'Save a PNG with detections (S)', '保存带检测框的 PNG（S）')}
                      >
                        <Download size={10} /> {pick(language, 'Snapshot', '截图')}
                      </button>
                    </span>
                  )}

                  {loadState.status === 'loading' && (
                    <div className="absolute bottom-3 left-3 rounded border border-[var(--color-line)] bg-[rgba(7,8,10,0.86)] px-2.5 py-1.5">
                      <div className="flex items-center justify-between gap-3">
                        <span className="mono text-[9px] tracking-[0.14em] text-[var(--color-signal)]">
                          {pick(
                            language,
                            LOAD_LABELS[loadState.phase].en,
                            LOAD_LABELS[loadState.phase].zh,
                          ).toUpperCase()}
                        </span>
                        <span className="mono text-[9px] text-[var(--color-muted)]">
                          {loadState.progress > 0 ? `${Math.round(loadState.progress * 100)}%` : '…'}
                        </span>
                      </div>
                      {loadState.progress > 0 ? (
                        <Progress value={loadState.progress} className="mt-1.5 w-40" />
                      ) : (
                        <IndeterminateBar className="mt-1.5 w-40" />
                      )}
                    </div>
                  )}

                  {loadState.status === 'error' && loadState.error && (
                    <StageLoadError error={loadState.error} onRetry={retryLoad} deadEngine={deadEngine} />
                  )}

                  {!source && !sourceError && (
                    <div className="absolute inset-0 grid place-items-center p-6 text-center">
                      <svg
                        className="pointer-events-none absolute inset-6 text-[var(--color-line)]"
                        viewBox="0 0 100 100"
                        preserveAspectRatio="none"
                        aria-hidden="true"
                      >
                        <path
                          d="M1 12V1h11M88 1h11v11M99 88v11H88M12 100H1V88"
                          stroke="currentColor"
                          strokeWidth="0.6"
                          fill="none"
                        />
                      </svg>
                      <div>
                        <span className="mx-auto grid h-11 w-11 place-items-center rounded-lg border border-[rgba(200,255,77,0.3)] bg-[rgba(200,255,77,0.06)]">
                          <ScanEye size={20} className="text-[var(--color-signal)]" />
                        </span>
                        <p className="mt-3 text-[13px] text-[var(--color-muted)]">
                          {pick(language, 'Choose a source to begin', '选择素材开始推理')}
                        </p>
                        <p className="mt-1 text-[11px] text-[var(--color-dim)]">
                          {pick(
                            language,
                            'Pick a sample, add your own media, or start the camera. The LiteRT runtime loads on demand after the first source is ready.',
                            '选择一个示例、添加你自己的素材，或启动摄像头。LiteRT 运行时会在第一个素材就绪后按需加载。',
                          )}
                        </p>
                      </div>
                    </div>
                  )}

                  {sourceError && (
                    <div className="pointer-events-none absolute inset-0 grid place-items-center bg-[rgba(7,8,10,0.88)] p-6 text-center">
                      <div className="max-w-md">
                        <p className="mono text-[9px] tracking-[0.14em] text-[var(--color-amber)]">
                          {pick(language, 'SOURCE ERROR', '素材加载失败')}
                        </p>
                        <p className="mt-2 text-[12px] leading-relaxed text-[var(--color-text)]">
                          {localizeError(new Error(sourceError), language)}
                        </p>
                        <p className="mt-2 text-[10.5px] text-[var(--color-dim)]">
                          {pick(language, 'Pick a sample or another file to continue.', '请选择示例或其他文件继续。')}
                        </p>
                      </div>
                    </div>
                  )}

                  {detectError && (
                    <div className="absolute inset-x-3 top-12 z-10 rounded border border-[rgba(255,180,84,0.35)] bg-[rgba(7,8,10,0.92)] p-2.5 text-left">
                      <p className="mono text-[9px] tracking-[0.14em] text-[var(--color-amber)]">
                        {pick(language, 'INFERENCE ERROR', '推理失败')}
                      </p>
                      <p className="mt-1 text-[11px] leading-relaxed text-[var(--color-text)]">
                        {localizeError(new Error(detectError), language)}
                      </p>
                      {isDeadEngineError(detectError) && (
                        <button type="button" className="btn btn-sm mt-2" onClick={retryLoad}>
                          {pick(language, 'Reload model', '重新加载模型')}
                        </button>
                      )}
                    </div>
                  )}
                </div>

                {source && loadState.status === 'ready' && (
                  <span className="group absolute right-3 top-3 z-10 block">
                    <button
                      type="button"
                      className="overlay-chip"
                      aria-label={pick(language, 'Performance details', '性能详情')}
                      aria-expanded={perfOpen}
                      title={pick(language, 'Inference time — hover for details', '推理耗时 —— 悬停查看详情')}
                      onClick={() => setPerfOpen((open) => !open)}
                    >
                      <Gauge size={10} />
                      {result ? formatMs(result.timing.inferenceMs) : '—'}
                    </button>
                    <span
                      className={cn(
                        'absolute right-0 top-full z-20 mt-1.5 block w-72 rounded-lg border border-[var(--color-line)] bg-[rgba(7,8,10,0.96)] p-3 text-left shadow-xl transition-opacity',
                        perfOpen
                          ? 'opacity-100'
                          : 'pointer-events-none opacity-0 group-hover:pointer-events-auto group-hover:opacity-100',
                      )}
                    >
                      <Sparkline values={history} />
                      <div className="mt-2">
                        <KeyValue
                          rows={[
                            {
                              label: pick(language, 'FPS', '帧率'),
                              value: <span data-runtime="fps">{live && fps > 0 ? fps.toFixed(0) : '—'}</span>,
                            },
                            {
                              label: pick(language, 'Inference', '推理'),
                              value: result ? formatMs(result.timing.inferenceMs) : '—',
                            },
                            {
                              label: pick(language, 'Preprocess', '预处理'),
                              value: result ? formatMs(result.timing.preprocessMs) : '—',
                            },
                            {
                              label: pick(language, 'Postprocess', '后处理'),
                              value: result ? formatMs(result.timing.postprocessMs) : '—',
                            },
                            {
                              label: pick(language, 'Total', '总计'),
                              value: result ? formatMs(result.timing.totalMs) : '—',
                            },
                            {
                              label: pick(language, 'Backend', '后端'),
                              value: <span data-runtime="backend">{backend ? backend.toUpperCase() : '—'}</span>,
                            },
                            {
                              label: pick(language, 'Compile', '编译'),
                              value: <span data-runtime="compile">{report ? formatMs(report.compileMs) : '—'}</span>,
                            },
                            {
                              label: pick(language, 'Warm run', '预热运行'),
                              value: <span data-runtime="warm">{report ? formatMs(report.warmMs) : '—'}</span>,
                            },
                            {
                              label: pick(language, 'Acceleration', '加速覆盖'),
                              value: (
                                <span data-runtime="delegation">
                                  {report
                                    ? report.fullyAccelerated
                                      ? pick(language, 'fully accelerated', '完全加速')
                                      : pick(language, 'partially accelerated', '部分加速')
                                    : '—'}
                                </span>
                              ),
                            },
                            {
                              label: pick(language, 'Task model', '任务模型'),
                              value: (
                                <span data-runtime="task">{engine?.task ? taskLabel(engine.task, language) : '—'}</span>
                              ),
                            },
                            {
                              label: pick(language, 'Outputs', '输出'),
                              value: <span data-runtime="outputs">{outputSummary || '—'}</span>,
                            },
                            {
                              label: pick(language, 'Values', '数值'),
                              value: (
                                <span data-runtime="values">
                                  {report
                                    ? report.outputs.every((output) => output.finite)
                                      ? pick(language, 'values valid', '数值正常')
                                      : pick(language, 'invalid values present', '存在无效值')
                                    : '—'}
                                </span>
                              ),
                            },
                            {
                              label: pick(language, 'Resolution', '分辨率'),
                              value: result
                                ? `${result.width}×${result.height}`
                                : source
                                  ? `${source.width}×${source.height}`
                                  : '—',
                            },
                            {
                              label: pick(language, 'Model input', '模型输入'),
                              value: engine ? `${engine.inputSize}×${engine.inputSize}` : '—',
                            },
                          ]}
                        />
                      </div>
                    </span>
                  </span>
                )}
              </div>

              <div className="mt-3 flex flex-wrap items-center gap-2">
                <span className="flex flex-wrap items-center gap-x-3 gap-y-1.5 text-[10px] text-[var(--color-dim)]">
                  <span className="inline-flex items-center gap-1.5">
                    <KeyHint>{pick(language, 'space', '空格')}</KeyHint> {pick(language, 'pause', '暂停')}
                  </span>
                  <span className="inline-flex items-center gap-1.5">
                    <KeyHint>r</KeyHint> {pick(language, 'reset', '重置')}
                  </span>
                  <span className="inline-flex items-center gap-1.5">
                    <KeyHint>s</KeyHint> {pick(language, 'snapshot', '截图')}
                  </span>
                </span>
                <span className="ml-auto flex flex-wrap items-center gap-2">
                  {source && (
                    <span className="chip">
                      {paused ? (
                        <>
                          <Pause size={10} /> {pick(language, 'paused', '已暂停')}
                        </>
                      ) : (
                        <>
                          {live && <span className="live-dot" />}
                          {live ? pick(language, 'running', '运行中') : pick(language, 'still image', '静态图片')}
                        </>
                      )}
                    </span>
                  )}
                  {source && (
                    <span className="chip">
                      {source.width}×{source.height}
                    </span>
                  )}
                  {source && boxedEngine && (
                    <span className="chip">
                      {pick(language, `${detections.length} objects`, `${detections.length} 个目标`)}
                    </span>
                  )}
                  {notice && <span className="chip chip-signal">{notice}</span>}
                </span>
              </div>

              <input ref={imageInputRef} type="file" accept="image/*" className="hidden" onChange={onImageFile} />
              <input ref={videoInputRef} type="file" accept="video/*" className="hidden" onChange={onVideoFile} />

              {engine && !detectionEngine && engine.task && TASK_HEAD_NOTES[engine.task] && (
                <Callout tone="note" title={taskLabel(engine.task, language)} className="mt-3">
                  {pick(language, TASK_HEAD_NOTES[engine.task]!.en, TASK_HEAD_NOTES[engine.task]!.zh)}
                </Callout>
              )}
            </div>
          </Panel>

          <Panel
            title={pick(language, 'Inference and display settings', '推理与显示设置')}
            subtitle={pick(
              language,
              'Applied to the next frame; a still image re-runs immediately.',
              '设置应用于下一帧；静态图片会立即重新推理。',
            )}
          >
            <div className="grid gap-4 sm:grid-cols-3">
              <SliderField
                label={pick(language, 'Confidence threshold', '置信度阈值')}
                value={controls.conf}
                min={0.05}
                max={0.95}
                step={0.05}
                format={(value) => value.toFixed(2)}
                onChange={(conf) => updateControls({ conf })}
              />
              <SliderField
                label={pick(language, 'IoU threshold (NMS)', 'IoU 阈值（NMS）')}
                value={controls.iou}
                min={0.1}
                max={0.9}
                step={0.05}
                format={(value) => value.toFixed(2)}
                onChange={(iou) => updateControls({ iou })}
              />
              <SliderField
                label={pick(language, 'Maximum detections', '最大检测数')}
                value={controls.maxDet}
                min={1}
                max={300}
                step={1}
                format={(value) => String(value)}
                onChange={(maxDet) => updateControls({ maxDet })}
              />
            </div>

            <div className="mt-4 flex flex-wrap gap-x-5 gap-y-2 text-[11px] text-[var(--color-muted)]">
              <Toggle
                label={pick(language, 'Track objects', '目标跟踪')}
                checked={controls.tracking}
                onChange={(tracking) => updateControls({ tracking })}
              />
              <Toggle
                label={pick(language, 'Show boxes', '显示检测框')}
                checked={controls.showBoxes}
                onChange={(showBoxes) => updateControls({ showBoxes })}
              />
              <Toggle
                label={pick(language, 'Show labels', '显示类别标签')}
                checked={controls.showLabels}
                onChange={(showLabels) => updateControls({ showLabels })}
              />
              <Toggle
                label={pick(language, 'Show IDs in labels', '在标签中显示 ID')}
                checked={controls.showTrackIds}
                disabled={!controls.tracking}
                onChange={(showTrackIds) => updateControls({ showTrackIds })}
              />
            </div>

            <div className="mt-4 border-t border-[var(--color-line-soft)] pt-3">
              {boxedEngine ? (
                <>
                  <div className="flex items-center justify-between gap-2">
                    <h3 className="eyebrow">
                      {pick(language, 'Visible classes', '显示类别')}{' '}
                      {labels.length > 0 && <span className="text-[var(--color-dim)]">{labels.length}</span>}
                    </h3>
                    <span className="flex items-center gap-3">
                      <button
                        type="button"
                        className="btn btn-sm px-2 py-0.5 text-[10px]"
                        onClick={() => applyHidden(new Set())}
                      >
                        {pick(language, 'Show all', '显示全部')}
                      </button>
                      <button
                        type="button"
                        className="btn btn-sm px-2 py-0.5 text-[10px]"
                        onClick={() => applyHidden(new Set(labels.map((_, index) => index)))}
                      >
                        {pick(language, 'Hide all', '隐藏全部')}
                      </button>
                    </span>
                  </div>
                  <ClassFilter labels={displayLabels} hidden={controls.hidden} onChange={applyHidden} />
                </>
              ) : (
                <p className="text-[10.5px] leading-relaxed text-[var(--color-dim)]">
                  {pick(
                    language,
                    'This task model reports a frame-level result, so the confidence, IoU and class controls do not apply.',
                    '此任务模型输出整帧结果，置信度、IoU 与类别筛选不适用。',
                  )}
                </p>
              )}
            </div>
          </Panel>
        </div>

        <div className="min-w-0 space-y-4">
          <ModelPicker
            selection={selection}
            onSelect={selectModel}
            litert={litert}
            compiledModels={compiledModels}
            compileState={compileModel.state}
            onCompilePt={(file) => {
              void compileModel.compilePt(file).then((result) => {
                if (!result) return;
                notifyDataChanged();
                refreshInventory();
                selectModel({ kind: 'local', id: result.meta.id }, result.meta.task);
              });
            }}
            loading={loadState.status === 'loading'}
            phase={loadState.phase}
            progress={loadState.progress}
            error={loadState.error}
            onRetry={retryLoad}
            deadEngine={deadEngine}
            task={selectedTask}
            // The stage overlay above already shows this failure, with the zoo advice.
            showError={loadState.status !== 'error'}
          />

          <DetectionsPanel
            detections={detections}
            maxDet={controls.maxDet}
            extras={result?.extras}
            labels={displayLabels}
            task={engine?.task ?? selectedTask}
            hasSource={source !== null}
            hasResult={result !== null}
            allHidden={allHidden}
            width={result?.width ?? source?.width}
            height={result?.height ?? source?.height}
          />
        </div>
      </div>
    </>
  );
}

/** Stage-level failure: below xl the picker is under the settings panel. */
export function StageLoadError({
  error,
  onRetry,
  deadEngine = false,
}: {
  error: string;
  onRetry: () => void;
  deadEngine?: boolean;
}) {
  return (
    <div className="absolute inset-0 z-20 grid place-items-center bg-[rgba(7,8,10,0.92)] p-6 text-center">
      <div className="max-w-sm text-left">
        <LoadFailureNotice error={error} onRetry={onRetry} deadEngine={deadEngine} />
      </div>
    </div>
  );
}

function SliderField({
  label,
  value,
  min,
  max,
  step,
  format,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  format: (value: number) => string;
  onChange: (value: number) => void;
}) {
  return (
    <div>
      <div className="flex items-baseline justify-between gap-2">
        <span className="label mb-0">{label}</span>
        <span className="mono text-[10px] text-[var(--color-text)]">{format(value)}</span>
      </div>
      <input
        type="range"
        className="range mt-1"
        aria-label={label}
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(event) => onChange(Number(event.target.value))}
      />
    </div>
  );
}

function Toggle({
  label,
  checked,
  disabled = false,
  onChange,
}: {
  label: string;
  checked: boolean;
  disabled?: boolean;
  onChange: (checked: boolean) => void;
}) {
  return (
    <label className={cn('inline-flex items-center gap-2', disabled ? 'opacity-40' : 'cursor-pointer')}>
      <input
        type="checkbox"
        className="checkbox"
        checked={checked}
        disabled={disabled}
        onChange={(event) => onChange(event.target.checked)}
      />
      <span>{label}</span>
    </label>
  );
}

/**
 * Memoised so a 20 Hz live result does not re-render eighty checkboxes; it only
 * updates when the visible class set changes.
 */
const ClassFilter = memo(function ClassFilter({
  labels,
  hidden,
  onChange,
}: {
  labels: string[];
  hidden: ReadonlySet<number>;
  onChange: (hidden: Set<number>) => void;
}) {
  const { language } = useLanguage();
  if (labels.length === 0) {
    return (
      <p className="mt-2 text-[11px] text-[var(--color-dim)]">
        {pick(language, 'Load a model to list its classes.', '加载模型后即可列出其类别。')}
      </p>
    );
  }
  return (
    <div className="scroll-thin mt-2 grid max-h-[190px] grid-cols-2 gap-x-3 gap-y-1 overflow-y-auto pr-1 sm:grid-cols-3">
      {labels.map((label, index) => {
        const visible = !hidden.has(index);
        return (
          <label
            key={label}
            className="flex min-w-0 cursor-pointer items-center gap-1.5 text-[11px] text-[var(--color-muted)]"
          >
            <input
              type="checkbox"
              className="checkbox"
              checked={visible}
              onChange={() => {
                const next = new Set(hidden);
                if (visible) next.add(index);
                else next.delete(index);
                onChange(next);
              }}
            />
            <span className="h-1.5 w-1.5 shrink-0 rounded-full" style={{ background: classColor(index) }} />
            <span className="truncate">{label}</span>
          </label>
        );
      })}
    </div>
  );
});
