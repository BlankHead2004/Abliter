import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError } from "./api";

/** Poll `fn` every `ms` while `active` is true (the first fetch always happens). */
export function usePoll<T>(fn: () => Promise<T>, ms: number, deps: unknown[], active: (d: T | null) => boolean = () => true) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<ApiError | Error | null>(null);
  const [loading, setLoading] = useState(true);
  const fnRef = useRef(fn);
  fnRef.current = fn;
  const dataRef = useRef<T | null>(null);

  const reload = useCallback(async () => {
    try {
      const d = await fnRef.current();
      dataRef.current = d;
      setData(d);
      setError(null);
    } catch (e) {
      setError(e as Error);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    setLoading(true);
    dataRef.current = null;
    setData(null);
    let stopped = false;
    let timer: number | undefined;
    const tick = async () => {
      await reload();
      if (!stopped && active(dataRef.current)) timer = window.setTimeout(tick, ms);
    };
    void tick();
    return () => {
      stopped = true;
      window.clearTimeout(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);

  return { data, error, loading, reload };
}
