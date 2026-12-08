import { createContext, type ReactNode, useCallback, useContext, useEffect, useMemo, useState } from 'react';
import { listCompiledModels } from '@/lib/engine/store';
import { DATA_CHANGED_EVENT } from '@/lib/events';
import { capabilities } from '@/lib/inference/client';
import { estimateStorage } from '@/lib/storage';
import { type GpuAdapterSource, hasWebgpuAdapter } from '@/lib/webgpu';

export interface AppStatus {
  loading: boolean;
  compiledModels: number;
  storage: { usage: number; quota: number } | null;
  capabilities: ReturnType<typeof capabilities>;
  refresh: () => void;
}

const initial: AppStatus = {
  loading: true,
  compiledModels: 0,
  storage: null,
  capabilities: { webgpu: false, crossOriginIsolated: false, cores: 1 },
  refresh: () => undefined,
};

const StatusContext = createContext<AppStatus>(initial);

/**
 * The adapter probe runs once per tab; the inference worker requests its own
 * adapter separately. `capabilities()` only reports whether `navigator.gpu`
 * exists, so the result here overrides its `webgpu` flag.
 */
let webgpuProbe: Promise<boolean> | null = null;

function probeWebgpu(): Promise<boolean> {
  if (!webgpuProbe) {
    const gpu = (navigator as Navigator & { gpu?: GpuAdapterSource }).gpu;
    webgpuProbe = hasWebgpuAdapter(gpu);
  }
  return webgpuProbe;
}

export function AppStatusProvider({ children }: { children: ReactNode }) {
  type StatusState = Omit<AppStatus, 'refresh'>;
  const [state, setState] = useState<StatusState>({
    loading: true,
    compiledModels: 0,
    storage: null,
    capabilities: { webgpu: false, crossOriginIsolated: false, cores: 1 },
  });

  const refresh = useCallback(() => {
    void (async () => {
      try {
        const webgpu = await probeWebgpu();
        const resolved = { ...capabilities(), webgpu };
        // Publish capabilities as soon as they are known: the storage probes
        // below can fail on a locked-down browser, and the capability chip
        // must not keep showing the neutral placeholder in that case.
        setState((current) => ({ ...current, capabilities: resolved }));
        const [compiledModels, storage] = await Promise.all([listCompiledModels(), estimateStorage()]);
        setState({
          loading: false,
          compiledModels: compiledModels.length,
          storage,
          capabilities: resolved,
        });
      } catch {
        setState((current) => ({ ...current, loading: false }));
      }
    })();
  }, []);

  useEffect(() => {
    refresh();
    const onChange = () => refresh();
    window.addEventListener(DATA_CHANGED_EVENT, onChange);
    const timer = window.setInterval(() => {
      if (document.visibilityState === 'visible') refresh();
    }, 30_000);
    return () => {
      window.removeEventListener(DATA_CHANGED_EVENT, onChange);
      window.clearInterval(timer);
    };
  }, [refresh]);

  const value = useMemo<AppStatus>(() => ({ ...state, refresh }), [state, refresh]);
  return <StatusContext.Provider value={value}>{children}</StatusContext.Provider>;
}

export function useAppStatus(): AppStatus {
  return useContext(StatusContext);
}
