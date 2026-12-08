import { useCallback, useEffect, useRef, useState } from 'react';
import {
  emptyProgress,
  isCoursePassed,
  LEARN_PROGRESS_KEY,
  type LearnProgress,
  parseProgress,
  readProgress,
  setCoursePassed,
  setLessonCompleted,
  writeProgress,
} from '@/lib/learn';

/**
 * Union two records so a write from this tab never erases a lesson another tab
 * completed; entries in `current` win when both know the same key.
 */
function mergeProgress(stored: LearnProgress, current: LearnProgress): LearnProgress {
  return {
    version: 1,
    completed: { ...stored.completed, ...current.completed },
    passed: { ...stored.passed, ...current.passed },
  };
}

/** Lesson completion and course passes persisted in localStorage, shared by the Learn room. */
export function useLearnProgress() {
  // SSR may not touch localStorage; start from the same empty state the
  // prerendered document rendered, then hydrate the real progress.
  const [progress, setProgress] = useState<LearnProgress>(emptyProgress);
  // The latest record by reference, so two actions in one tick still merge
  // against each other instead of a stale render's state.
  const progressRef = useRef<LearnProgress>(emptyProgress());
  const [saveError, setSaveError] = useState(false);

  useEffect(() => {
    const stored = readProgress();
    progressRef.current = stored;
    setProgress(stored);
  }, []);

  // Another tab may change the record; adopt its version instead of replaying
  // stale state over it on the next write.
  useEffect(() => {
    const onStorage = (event: StorageEvent) => {
      if (event.key !== LEARN_PROGRESS_KEY) return;
      const next = parseProgress(event.newValue);
      progressRef.current = next;
      setProgress(next);
    };
    window.addEventListener('storage', onStorage);
    return () => window.removeEventListener('storage', onStorage);
  }, []);

  const update = useCallback((change: (base: LearnProgress) => LearnProgress) => {
    const next = change(mergeProgress(readProgress(), progressRef.current));
    progressRef.current = next;
    setProgress(next);
    // A refused write still updates this tab; the warning says it will not
    // survive a reload.
    setSaveError(!writeProgress(next));
  }, []);

  const setCompleted = useCallback(
    (slug: string, completed: boolean) => {
      update((base) => setLessonCompleted(base, slug, completed));
    },
    [update],
  );

  const setPassed = useCallback(
    (courseId: string, passed: boolean) => {
      update((base) => setCoursePassed(base, courseId, passed));
    },
    [update],
  );

  const reset = useCallback(() => {
    const next = emptyProgress();
    progressRef.current = next;
    setSaveError(!writeProgress(next));
    setProgress(next);
  }, []);

  return {
    progress,
    saveError,
    setCompleted,
    setPassed,
    isPassed: (courseId: string) => isCoursePassed(progress, courseId),
    reset,
  };
}
