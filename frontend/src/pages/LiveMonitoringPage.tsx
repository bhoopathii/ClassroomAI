import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Camera,
  CameraOff,
  Check,
  ChevronDown,
  Loader2,
  Pause,
  Play,
  SlidersHorizontal,
  Square,
  Upload,
  Video,
} from 'lucide-react';
import { useClassroomSession } from '../context/ClassroomContext';
import { getBehaviourMeta } from '../constants/behaviours';
import {
  Badge,
  Button,
  Card,
  CardHeader,
  EmptyState,
  Select,
} from '../components/ui';

export const LiveMonitoringPage: React.FC = () => {
  const {
    selectedClassroom,
    selectedClassroomId,
    sessions,
    selectedSession,
    selectedSessionId,
    setSelectedSessionId,
    enrolledStudents,
    reviewQueue,
    isActionPending,
    actionLoading,
    liveCamStatus,
    liveStream,
    latestFrame,
    estimatedFps,
    liveCamError,
    videoStatusMsg,
    clearVideoStatusMsg,
    uploadedVideoUrl,
    uploadedVideoName,
    annotatedFrameUrl,
    videoTimeline,
    replayIndex,
    setReplayIndex,
    replayPlaying,
    setReplayPlaying,
    videoProgress,
    clearAnnotatedPreview,
    startLiveCamera,
    pauseLiveCamera,
    resumeLiveCamera,
    stopLiveCamera,
    startLecture,
    stopLecture,
    processVideoSource,
    uploadVideoFile,
    confirmTrack,
  } = useClassroomSession();

  const [sourceDrawerOpen, setSourceDrawerOpen] = useState(false);
  const [videoSourcePath, setVideoSourcePath] = useState('');
  const [videoMaxFrames, setVideoMaxFrames] = useState(30);
  const [quickTitle, setQuickTitle] = useState('');
  const [videoDimensions, setVideoDimensions] = useState<{ w: number; h: number }>({
    w: 16,
    h: 9,
  });
  const [trackStudentDrafts, setTrackStudentDrafts] = useState<Record<number, string>>({});
  const [showOriginalClip, setShowOriginalClip] = useState(false);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const startingLecture = isActionPending('startLecture');
  const stoppingLecture = isActionPending('stopLecture');
  const processingVideo = isActionPending('processVideo');
  const uploadingVideo = isActionPending('uploadVideo');

  useEffect(() => {
    if (videoProgress) {
      setShowOriginalClip(false);
    }
  }, [videoProgress]);

  useEffect(() => {
    const videoEl = videoRef.current;
    if (!videoEl) return;

    if (!liveStream) {
      videoEl.srcObject = null;
      return;
    }

    videoEl.srcObject = liveStream;
    videoEl.play().catch(() => {});

    const syncDims = () => {
      if (videoEl.videoWidth > 0 && videoEl.videoHeight > 0) {
        setVideoDimensions({ w: videoEl.videoWidth, h: videoEl.videoHeight });
      }
    };

    videoEl.addEventListener('loadedmetadata', syncDims);
    videoEl.addEventListener('resize', syncDims);
    syncDims();

    return () => {
      videoEl.removeEventListener('loadedmetadata', syncDims);
      videoEl.removeEventListener('resize', syncDims);
    };
  }, [liveStream]);

  useEffect(() => {
    const canvas = overlayCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    if (!latestFrame || liveCamStatus === 'idle') {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      return;
    }

    const vidW = videoRef.current?.videoWidth || videoDimensions.w;
    const vidH = videoRef.current?.videoHeight || videoDimensions.h;
    if (vidW <= 0 || vidH <= 0) return;

    if (canvas.width !== vidW) canvas.width = vidW;
    if (canvas.height !== vidH) canvas.height = vidH;
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const srcW = latestFrame.frame_width || vidW;
    const srcH = latestFrame.frame_height || vidH;
    const scaleX = srcW > 0 ? vidW / srcW : 1;
    const scaleY = srcH > 0 ? vidH / srcH : 1;

    for (const obs of latestFrame.observations) {
      const [rx1, ry1, rx2, ry2] = obs.box;
      const x1 = Math.round(rx1 * scaleX);
      const y1 = Math.round(ry1 * scaleY);
      const x2 = Math.round(rx2 * scaleX);
      const y2 = Math.round(ry2 * scaleY);
      const strokeColor = obs.is_verified ? '#16A34A' : '#FFFFFF';
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = 2;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

      const nameOrStatus = obs.student_name || (obs.is_verified ? 'Verified' : 'Unknown');
      const behLabel = getBehaviourMeta(obs.behaviour).shortLabel;
      const confPct = Math.round((obs.confidence || 0) * 100);
      const label = `#${obs.track_id} ${nameOrStatus} • ${behLabel} (${confPct}%)`;

      ctx.font = '500 12px Inter, -apple-system, sans-serif';
      const textWidth = ctx.measureText(label).width;
      const tagHeight = 20;
      const tagY = Math.max(0, y1 - tagHeight);

      ctx.fillStyle = obs.is_verified ? '#16A34A' : '#111111';
      ctx.fillRect(x1, tagY, textWidth + 10, tagHeight);
      ctx.fillStyle = '#FFFFFF';
      ctx.fillText(label, x1 + 5, tagY + 14);
    }
  }, [latestFrame, liveCamStatus, videoDimensions.h, videoDimensions.w]);

  const telemetry = useMemo(() => {
    const observations = latestFrame?.observations || [];
    const detectedCount = latestFrame?.active_students ?? 0;
    const verifiedCount = observations.filter((o) => o.is_verified).length;
    const unverifiedCount = observations.filter((o) => !o.is_verified).length;
    const avgConf =
      observations.length > 0
        ? Math.round(
            (observations.reduce((sum, o) => sum + (o.confidence || 0), 0) /
              observations.length) *
              100
          )
        : 0;
    return {
      observations,
      detectedCount,
      verifiedCount,
      unverifiedCount,
      avgConf,
      latencyMs: latestFrame?.latency_ms ?? 0,
    };
  }, [latestFrame]);

  const isSessionActive = selectedSession?.status === 'ACTIVE';
  const uncertainTracks = reviewQueue?.uncertain_tracks || [];

  return (
    <div className="space-y-5">
      {/* Control Bar */}
      <Card padding="md">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2.5">
            <Badge
              tone={
                liveCamStatus === 'active'
                  ? 'success'
                  : liveCamStatus === 'idle'
                    ? 'error'
                    : 'neutral'
              }
              pulse={liveCamStatus === 'active'}
            >
              {liveCamStatus === 'active'
                ? 'LIVE'
                : liveCamStatus === 'paused'
                  ? 'Paused'
                  : liveCamStatus === 'starting'
                    ? 'Connecting'
                    : 'Offline'}
            </Badge>

            <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-[#F7F7F8] border border-[#E5E5E7] text-[12px] font-medium text-[#111111]">
              <Camera className="w-3.5 h-3.5 text-[#6E6E73]" strokeWidth={1.5} />
              Built-in Laptop Camera
            </span>

            <div className="w-56">
              <Select
                aria-label="Session"
                value={selectedSessionId}
                onChange={(e) => setSelectedSessionId(e.target.value)}
                containerClassName="w-full"
              >
                {sessions.length === 0 && <option value="">No sessions</option>}
                {sessions.map((s) => (
                  <option key={s.id} value={s.id}>
                    [{s.status}] {s.subject_title}
                  </option>
                ))}
              </Select>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {!isSessionActive ? (
              <div className="flex items-center gap-2">
                <input
                  type="text"
                  value={quickTitle}
                  onChange={(e) => setQuickTitle(e.target.value)}
                  placeholder="Lecture title"
                  className="h-8 w-44 px-3 text-[13px] bg-white border border-[#E5E5E7] rounded-lg focus:outline-none focus:border-[#111111]"
                />
                <Button
                  variant="primary"
                  size="sm"
                  disabled={!selectedClassroomId || actionLoading}
                  loading={startingLecture}
                  icon={<Play className="w-3.5 h-3.5" strokeWidth={1.5} />}
                  onClick={async () => {
                    const created = await startLecture(quickTitle, 60);
                    if (created) setQuickTitle('');
                  }}
                >
                  Start Lecture
                </Button>
              </div>
            ) : (
              <>
                {liveCamStatus === 'idle' && (
                  <Button
                    variant="primary"
                    size="sm"
                    disabled={processingVideo || uploadingVideo}
                    icon={<Camera className="w-3.5 h-3.5" strokeWidth={1.5} />}
                    onClick={() => void startLiveCamera()}
                  >
                    Open Live Camera
                  </Button>
                )}

                {liveCamStatus === 'starting' && (
                  <Button variant="secondary" size="sm" loading disabled>
                    Connecting
                  </Button>
                )}

                {liveCamStatus === 'active' && (
                  <Button
                    variant="secondary"
                    size="sm"
                    icon={<Pause className="w-3.5 h-3.5" strokeWidth={1.5} />}
                    onClick={pauseLiveCamera}
                  >
                    Pause
                  </Button>
                )}

                {liveCamStatus === 'paused' && (
                  <Button
                    variant="primary"
                    size="sm"
                    icon={<Play className="w-3.5 h-3.5" strokeWidth={1.5} />}
                    onClick={resumeLiveCamera}
                  >
                    Resume
                  </Button>
                )}

                {(liveCamStatus === 'active' || liveCamStatus === 'paused') && (
                  <Button
                    variant="danger"
                    size="sm"
                    icon={<CameraOff className="w-3.5 h-3.5" strokeWidth={1.5} />}
                    onClick={stopLiveCamera}
                  >
                    Stop Camera
                  </Button>
                )}

                <Button
                  variant="secondary"
                  size="sm"
                  disabled={actionLoading && !stoppingLecture}
                  loading={stoppingLecture}
                  icon={<Square className="w-3.5 h-3.5" strokeWidth={1.5} />}
                  onClick={stopLecture}
                >
                  Stop Lecture
                </Button>
              </>
            )}

            <Button
              variant="secondary"
              size="sm"
              disabled={!isSessionActive}
              icon={<SlidersHorizontal className="w-3.5 h-3.5" strokeWidth={1.5} />}
              onClick={() => setSourceDrawerOpen((prev) => !prev)}
            >
              <span>Video Source</span>
              <ChevronDown
                className={`w-3.5 h-3.5 ml-0.5 transition-transform duration-200 ease-apple ${
                  sourceDrawerOpen && isSessionActive ? 'rotate-180' : ''
                }`}
                strokeWidth={1.5}
              />
            </Button>
          </div>
        </div>

        {/* Collapsible Video Source & Upload Panel */}
        <div
          className="ui-collapse"
          data-open={sourceDrawerOpen && isSessionActive ? 'true' : 'false'}
          aria-hidden={!(sourceDrawerOpen && isSessionActive)}
        >
          <div className="ui-collapse-inner">
            <div className="mt-4 pt-4 border-t border-[#E5E5E7] grid grid-cols-1 lg:grid-cols-12 gap-3 items-end">
              <div className="lg:col-span-5">
                <label className="block text-[12px] font-medium text-[#6E6E73] mb-1">
                  Video File Path
                </label>
                <input
                  type="text"
                  value={videoSourcePath}
                  onChange={(e) => setVideoSourcePath(e.target.value)}
                  placeholder={`Local video path or ${selectedClassroom?.camera_source || '0'}`}
                  className="w-full h-8 px-3 text-[13px] bg-white text-[#111111] border border-[#E5E5E7] rounded-lg focus:outline-none focus:border-[#111111]"
                />
              </div>

              <div className="lg:col-span-2">
                <label className="block text-[12px] font-medium text-[#6E6E73] mb-1">
                  Frames
                </label>
                <input
                  type="number"
                  min={1}
                  value={videoMaxFrames}
                  onChange={(e) => setVideoMaxFrames(Number(e.target.value))}
                  className="w-full h-8 px-3 text-[13px] tabular-nums bg-white text-[#111111] border border-[#E5E5E7] rounded-lg focus:outline-none focus:border-[#111111]"
                />
              </div>

              <div className="lg:col-span-5 flex flex-wrap items-center gap-2">
                <Button
                  variant="primary"
                  size="sm"
                  disabled={actionLoading && !processingVideo}
                  loading={processingVideo}
                  icon={<Video className="w-3.5 h-3.5" strokeWidth={1.5} />}
                  onClick={() => processVideoSource(videoSourcePath, videoMaxFrames)}
                >
                  Process Source
                </Button>

                <label
                  className={`inline-flex items-center gap-1.5 h-8 px-3.5 rounded-lg border border-[#E5E5E7] bg-white hover:bg-[#F7F7F8] text-[13px] font-medium text-[#111111] ui-interactive ${
                    uploadingVideo || actionLoading
                      ? 'opacity-50 pointer-events-none'
                      : 'cursor-pointer'
                  }`}
                >
                  {uploadingVideo ? (
                    <Loader2 className="w-3.5 h-3.5 animate-spin" strokeWidth={1.5} />
                  ) : (
                    <Upload className="w-3.5 h-3.5" strokeWidth={1.5} />
                  )}
                  <span>{uploadingVideo ? 'Uploading' : 'Upload Video'}</span>
                  <input
                    type="file"
                    accept="video/*"
                    className="hidden"
                    disabled={actionLoading}
                    onChange={(e) => {
                      const file = e.target.files?.[0];
                      e.target.value = '';
                      if (file) uploadVideoFile(file, videoMaxFrames);
                    }}
                  />
                </label>
              </div>
            </div>
          </div>
        </div>

        {(videoStatusMsg || liveCamError) && (
          <div className="mt-3 pt-3 border-t border-[#E5E5E7] flex items-center justify-between gap-2 text-[12px] animate-slide-down">
            <span className={liveCamError ? 'text-[#DC2626]' : 'text-[#111111] font-medium'}>
              {liveCamError || videoStatusMsg}
            </span>
            {videoStatusMsg && !liveCamError && (
              <button
                type="button"
                onClick={clearVideoStatusMsg}
                className="text-[#6E6E73] hover:text-[#111111] text-[11px] transition-[color,transform] duration-150 ease-apple active:scale-[0.96]"
              >
                Dismiss
              </button>
            )}
          </div>
        )}
      </Card>

      {/* Main Split: 16:9 Viewport + Telemetry Inspector */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
        <div className="xl:col-span-8">
          <Card className="overflow-hidden">
            <div className="px-4 py-3 border-b border-[#E5E5E7] flex items-center justify-between gap-2 bg-[#F7F7F8]">
              <span className="text-[13px] font-medium text-[#111111] truncate">
                Camera Preview
                {latestFrame
                  ? ` • #${latestFrame.frame_idx}`
                  : uploadedVideoName
                    ? ` • ${uploadedVideoName}`
                    : ' • Built-in Laptop Camera'}
                {videoProgress
                  ? ` • Analyzing ${videoProgress.processed}${videoProgress.total ? `/${videoProgress.total}` : ''}`
                  : ''}
              </span>
              <div className="flex items-center gap-3 text-[11px] text-[#6E6E73]">
                {!liveStream && uploadedVideoUrl && annotatedFrameUrl && !videoProgress && (
                  <button
                    type="button"
                    onClick={() => setShowOriginalClip((prev) => !prev)}
                    className="text-[#111111] hover:underline font-medium transition-[color,transform,opacity] duration-150 ease-apple active:scale-[0.96]"
                  >
                    {showOriginalClip ? 'Analyzed Replay' : 'Original Clip'}
                  </button>
                )}
                {!liveStream && (uploadedVideoUrl || annotatedFrameUrl) && !processingVideo && !uploadingVideo && (
                  <button
                    type="button"
                    onClick={() => {
                      setShowOriginalClip(false);
                      clearAnnotatedPreview();
                    }}
                    className="text-[#111111] hover:underline font-medium transition-[color,transform,opacity] duration-150 ease-apple active:scale-[0.96]"
                  >
                    Close Clip
                  </button>
                )}
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-1.5 h-1.5 rounded-full bg-[#16A34A]" />
                  Verified
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-1.5 h-1.5 rounded-full bg-[#111111]" />
                  Unverified
                </span>
              </div>
            </div>

            <div className="relative w-full aspect-video bg-[#111111] flex items-center justify-center overflow-hidden">
              {liveStream ? (
                <div
                  className={
                    videoDimensions.w / videoDimensions.h <= 16 / 9
                      ? 'relative h-full max-w-full flex items-center justify-center'
                      : 'relative w-full max-h-full flex items-center justify-center'
                  }
                  style={{ aspectRatio: `${videoDimensions.w} / ${videoDimensions.h}` }}
                >
                  <video ref={videoRef} autoPlay playsInline muted className="w-full h-full block" />
                  <canvas
                    ref={overlayCanvasRef}
                    className="absolute inset-0 w-full h-full pointer-events-none"
                  />
                  {liveCamStatus === 'paused' && (
                    <div className="absolute inset-0 bg-[#111111]/60 flex items-center justify-center animate-fade-in">
                      <span className="px-3.5 py-1.5 rounded-lg bg-white text-[#111111] text-[12px] font-medium animate-modal-in">
                        Paused
                      </span>
                    </div>
                  )}
                </div>
              ) : showOriginalClip && uploadedVideoUrl ? (
                <video
                  key={uploadedVideoUrl}
                  controls
                  playsInline
                  src={uploadedVideoUrl}
                  className="w-full h-full block object-contain bg-[#111111]"
                />
              ) : annotatedFrameUrl ? (
                <div className="relative w-full h-full flex items-center justify-center bg-[#111111]">
                  <img
                    src={annotatedFrameUrl}
                    alt="Analyzed classroom video frame"
                    className="w-full h-full object-contain block select-none"
                  />
                  {videoTimeline.length > 1 && !videoProgress && (
                    <div className="absolute inset-x-0 bottom-0 px-3 py-2 bg-[#111111]/80 backdrop-blur-sm flex items-center gap-3 text-white text-[11px] animate-fade-in">
                      <button
                        type="button"
                        onClick={() => setReplayPlaying(!replayPlaying)}
                        className="inline-flex items-center gap-1 px-2 py-1 rounded bg-white text-[#111111] font-medium hover:bg-white/90 shrink-0 ui-interactive"
                      >
                        {replayPlaying ? (
                          <>
                            <Pause className="w-3 h-3" strokeWidth={2} />
                            Pause
                          </>
                        ) : (
                          <>
                            <Play className="w-3 h-3" strokeWidth={2} />
                            Play
                          </>
                        )}
                      </button>
                      <input
                        type="range"
                        aria-label="Replay analyzed frames"
                        min={0}
                        max={videoTimeline.length - 1}
                        value={Math.min(replayIndex, videoTimeline.length - 1)}
                        onChange={(e) => {
                          setReplayPlaying(false);
                          setReplayIndex(Number(e.target.value));
                        }}
                        className="flex-1 accent-white cursor-pointer"
                      />
                      <span className="font-mono tabular-nums shrink-0">
                        {replayIndex + 1} / {videoTimeline.length}
                      </span>
                    </div>
                  )}
                </div>
              ) : uploadedVideoUrl ? (
                <video
                  key={uploadedVideoUrl}
                  controls
                  playsInline
                  src={uploadedVideoUrl}
                  className="w-full h-full block object-contain bg-[#111111]"
                />
              ) : (
                <div className="px-6 py-10 text-center space-y-3">
                  <Camera className="w-6 h-6 text-white/60 mx-auto" strokeWidth={1.5} />
                  <div className="text-[13px] font-medium text-white/90">
                    {isSessionActive ? 'Built-in Laptop Camera standby' : 'No active session'}
                  </div>
                  {isSessionActive && (
                    <Button
                      variant="secondary"
                      size="sm"
                      disabled={processingVideo || uploadingVideo}
                      onClick={() => void startLiveCamera()}
                      icon={<Camera className="w-3.5 h-3.5" strokeWidth={1.5} />}
                    >
                      Open Live Camera
                    </Button>
                  )}
                </div>
              )}
            </div>
          </Card>
        </div>

        {/* Right Telemetry Inspector */}
        <div className="xl:col-span-4 space-y-5">
          <Card>
            <CardHeader title="Telemetry" />
            <div className="p-4 grid grid-cols-2 gap-3">
              <div className="p-3 rounded-lg bg-[#F7F7F8] border border-[#E5E5E7]">
                <div className="text-[11px] text-[#6E6E73]">Detected</div>
                <div className="text-[18px] font-semibold text-[#111111] tabular-nums mt-0.5">
                  {telemetry.detectedCount}
                </div>
              </div>
              <div className="p-3 rounded-lg bg-[#F7F7F8] border border-[#E5E5E7]">
                <div className="text-[11px] text-[#6E6E73]">Verified</div>
                <div className="text-[18px] font-semibold text-[#111111] tabular-nums mt-0.5">
                  {telemetry.verifiedCount}
                </div>
              </div>
              <div className="p-3 rounded-lg bg-[#F7F7F8] border border-[#E5E5E7]">
                <div className="text-[11px] text-[#6E6E73]">Track IDs</div>
                <div className="text-[18px] font-semibold text-[#111111] tabular-nums mt-0.5">
                  {Math.max(telemetry.unverifiedCount, uncertainTracks.length)}
                </div>
              </div>
              <div className="p-3 rounded-lg bg-[#F7F7F8] border border-[#E5E5E7]">
                <div className="text-[11px] text-[#6E6E73]">Confidence</div>
                <div className="text-[18px] font-semibold text-[#111111] tabular-nums mt-0.5">
                  {telemetry.avgConf}%
                </div>
              </div>
              <div className="col-span-2 p-3 rounded-lg bg-[#F7F7F8] border border-[#E5E5E7] flex items-center justify-between">
                <div>
                  <div className="text-[11px] text-[#6E6E73]">FPS</div>
                  <div className="text-[14px] font-semibold text-[#111111] tabular-nums mt-0.5">
                    {estimatedFps}
                  </div>
                </div>
                <div className="text-right">
                  <div className="text-[11px] text-[#6E6E73]">Latency</div>
                  <div className="text-[14px] font-semibold text-[#111111] tabular-nums mt-0.5">
                    {telemetry.latencyMs} ms
                  </div>
                </div>
              </div>
            </div>
          </Card>

          <Card>
            <CardHeader title="Detections" />
            {telemetry.observations.length === 0 ? (
              <EmptyState compact title="No detections" />
            ) : (
              <div className="divide-y divide-[#E5E5E7] max-h-64 overflow-y-auto">
                {telemetry.observations.map((obs) => {
                  const meta = getBehaviourMeta(obs.behaviour);
                  return (
                    <div
                      key={`${obs.track_id}-${obs.student_id || 'unknown'}`}
                      className="px-4 py-2.5 flex items-center justify-between gap-2 text-[12px]"
                    >
                      <div className="min-w-0">
                        <div className="flex items-center gap-2">
                          <span
                            className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                              obs.is_verified ? 'bg-[#16A34A]' : 'bg-[#111111]'
                            }`}
                          />
                          <span className="font-medium text-[#111111] truncate">
                            {obs.student_name || (obs.is_verified ? 'Verified' : 'Unknown')}
                          </span>
                          <span className="font-mono text-[11px] text-[#6E6E73] tabular-nums">
                            #{obs.track_id}
                          </span>
                        </div>
                        <div className="text-[11px] text-[#6E6E73] pl-3.5">
                          {meta.shortLabel}
                        </div>
                      </div>
                      <span className="font-mono text-[11px] text-[#111111] tabular-nums shrink-0">
                        {Math.round((obs.confidence || 0) * 100)}%
                      </span>
                    </div>
                  );
                })}
              </div>
            )}
          </Card>

          {isSessionActive && uncertainTracks.length > 0 && (
            <Card>
              <CardHeader title="Confirm Tracks" />
              <div className="divide-y divide-[#E5E5E7] max-h-60 overflow-y-auto">
                {uncertainTracks.map((track) => {
                  const chosenId = trackStudentDrafts[track.track_id] || '';
                  const confirming = isActionPending(`confirmTrack:${track.track_id}`);
                  return (
                    <div key={track.track_id} className="p-3.5 space-y-2 text-[12px]">
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-medium text-[#111111]">
                          {track.unknown_label || `Track #${track.track_id}`}
                        </span>
                        <span className="text-[11px] text-[#6E6E73] tabular-nums">
                          {track.observations} obs
                        </span>
                      </div>
                      <div className="flex items-center gap-2">
                        <Select
                          value={chosenId}
                          onChange={(e) =>
                            setTrackStudentDrafts((prev) => ({
                              ...prev,
                              [track.track_id]: e.target.value,
                            }))
                          }
                          containerClassName="flex-1"
                        >
                          <option value="">Select student</option>
                          {enrolledStudents.map((stu) => (
                            <option key={stu.id} value={stu.id}>
                              {stu.roll_number} — {stu.full_name}
                            </option>
                          ))}
                        </Select>
                        <Button
                          variant="primary"
                          size="xs"
                          disabled={!chosenId}
                          loading={confirming}
                          icon={<Check className="w-3.5 h-3.5" strokeWidth={1.5} />}
                          onClick={() => confirmTrack(track.track_id, chosenId)}
                        >
                          Confirm
                        </Button>
                      </div>
                    </div>
                  );
                })}
              </div>
            </Card>
          )}
        </div>
      </div>
    </div>
  );
};
