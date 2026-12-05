"use client";

import { MotionConfig } from "framer-motion";
import { useEffect, type ReactNode } from "react";
import { PrintHost } from "@/components/report/print-host";
import { useApiStatus } from "@/lib/store/api-status";
import { useWorkspace } from "@/lib/store/workspace";
import { ApiStatusController } from "./api-status-controller";

export function Providers({ children }: { children: ReactNode }) {
  useEffect(() => {
    useApiStatus.getState().restoreMode();
    void useWorkspace.persist.rehydrate();
  }, []);

  return (
    <MotionConfig reducedMotion="user">
      <ApiStatusController />
      {children}
      <PrintHost />
    </MotionConfig>
  );
}
