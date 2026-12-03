"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { CameraIcon, RefreshCwIcon } from "lucide-react";

import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Spinner } from "@/components/ui/spinner";

export function CameraDialog({
  onCapture,
}: {
  onCapture: (file: File) => void;
}) {
  const [open, setOpen] = useState(false);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  const stop = useCallback(() => {
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
  }, []);

  const start = useCallback(async () => {
    setError(null);
    setStarting(true);
    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error("This browser does not expose a camera API.");
      }
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          facingMode: { ideal: "environment" },
          width: { ideal: 1280 },
          height: { ideal: 960 },
        },
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
    } catch (err) {
      const message =
        err instanceof DOMException && err.name === "NotAllowedError"
          ? "Camera permission was denied. Allow access in your browser settings, or upload a photo instead."
          : "No camera was found. Upload a photo instead.";
      setError(message);
      stop();
    } finally {
      setStarting(false);
    }
  }, [stop]);

  const handleOpenChange = (next: boolean) => {
    setOpen(next);
    if (next) {
      void start();
    } else {
      stop();
    }
  };

  useEffect(() => stop, [stop]);

  const capture = () => {
    const video = videoRef.current;
    if (!video || video.videoWidth === 0) return;
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const context = canvas.getContext("2d");
    if (!context) return;
    context.drawImage(video, 0, 0, canvas.width, canvas.height);
    canvas.toBlob(
      (blob) => {
        if (!blob) return;
        const file = new File([blob], `camera-${Date.now()}.jpg`, {
          type: "image/jpeg",
        });
        onCapture(file);
        handleOpenChange(false);
      },
      "image/jpeg",
      0.92,
    );
  };

  return (
    <Dialog open={open} onOpenChange={handleOpenChange}>
      <DialogTrigger
        render={<Button variant="outline" size="sm" className="gap-1.5" />}
      >
        <CameraIcon className="size-3.5" />
        Use camera
      </DialogTrigger>
      <DialogContent className="sm:max-w-lg">
        <DialogHeader>
          <DialogTitle>Capture with your camera</DialogTitle>
          <DialogDescription>
            The frame is classified locally. Nothing is recorded or uploaded
            anywhere else.
          </DialogDescription>
        </DialogHeader>

        <div className="relative overflow-hidden rounded-xl border bg-black">
          <video
            ref={videoRef}
            playsInline
            muted
            className="aspect-[4/3] w-full object-cover"
          />
          <div className="pointer-events-none absolute inset-6 rounded-lg border border-white/30" />
          <span className="absolute left-3 top-3 inline-flex items-center gap-1.5 rounded-full bg-black/50 px-2 py-1 text-[10px] uppercase tracking-[0.16em] text-white backdrop-blur">
            <span className="size-1.5 animate-pulse rounded-full bg-emerald-400" />
            Camera preview
          </span>
          {starting ? (
            <div className="absolute inset-0 grid place-items-center bg-black/60 text-sm text-white">
              <span className="inline-flex items-center gap-2">
                <Spinner /> Starting camera…
              </span>
            </div>
          ) : null}
        </div>

        {error ? (
          <Alert variant="destructive">
            <AlertTitle>Camera unavailable</AlertTitle>
            <AlertDescription>{error}</AlertDescription>
          </Alert>
        ) : null}

        <div className="flex flex-wrap justify-end gap-2">
          <Button variant="outline" onClick={start} className="gap-1.5">
            <RefreshCwIcon className="size-4" />
            Retry
          </Button>
          <Button onClick={capture} disabled={starting || Boolean(error)}>
            <CameraIcon className="size-4" />
            Capture frame
          </Button>
        </div>
      </DialogContent>
    </Dialog>
  );
}
