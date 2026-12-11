import { useCallback, useEffect, useState } from "react";

import { apiCall } from "@/lib/api";

/** GET one API path. Fetches again when the path or `key` changes, or when refresh() is called. */
export function useApi<T>(path: string | null, key = "") {
  const [data, setData] = useState<T | null>(null);
  const [tick, setTick] = useState(0);

  useEffect(() => {
    if (!path) return;
    let stale = false;
    apiCall<T>("GET", path)
      .then((next) => !stale && setData(next))
      .catch(() => !stale && setData(null));
    return () => {
      stale = true;
    };
  }, [path, key, tick]);

  const refresh = useCallback(() => setTick((t) => t + 1), []);
  return { data, refresh };
}
