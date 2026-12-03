"use client";

import { useEffect, useRef, type ComponentPropsWithoutRef } from "react";

import { cn } from "@/lib/utils";

interface NumberTickerProps extends ComponentPropsWithoutRef<"span"> {
  value: number;
  startValue?: number;
  direction?: "up" | "down";
  delay?: number;
  decimalPlaces?: number;
}

/**
 * Counts from `startValue` to `value` once on mount.
 *
 * The registry version used a spring, which can take several seconds to settle
 * (and leaves the visible value a few units short of the target). A
 * requestAnimationFrame ease-out reaches the exact target in ~1.1s and runs
 * even when the component is below the fold, so it never displays "0" after the
 * user scrolls to it.
 */
export function NumberTicker({
  value,
  startValue = 0,
  direction = "up",
  delay = 0,
  className,
  decimalPlaces = 0,
  ...props
}: NumberTickerProps) {
  const ref = useRef<HTMLSpanElement>(null);

  useEffect(() => {
    const node = ref.current;
    if (!node) return;

    const from = direction === "down" ? value : startValue;
    const to = direction === "down" ? startValue : value;
    const duration = 1100;
    let frame = 0;

    const format = (current: number) =>
      new Intl.NumberFormat("en-US", {
        minimumFractionDigits: decimalPlaces,
        maximumFractionDigits: decimalPlaces,
      }).format(Number(current.toFixed(decimalPlaces)));

    const animate = () => {
      const started = performance.now();
      const tick = (now: number) => {
        const progress = Math.min(1, (now - started) / duration);
        const eased = 1 - Math.pow(1 - progress, 3);
        node.textContent = format(from + (to - from) * eased);
        if (progress < 1) frame = requestAnimationFrame(tick);
      };
      frame = requestAnimationFrame(tick);
    };

    const timeout = setTimeout(animate, delay * 1000);

    return () => {
      clearTimeout(timeout);
      cancelAnimationFrame(frame);
    };
  }, [value, startValue, direction, delay, decimalPlaces]);

  return (
    <span
      ref={ref}
      className={cn("inline-block tabular-nums", className)}
      {...props}
    >
      {startValue}
    </span>
  );
}
