import React, {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from 'react';
import {
  api,
  AttendanceRecordItem,
  AuditLogEntry,
  AuthTokenResponse,
  Classroom,
  EnrolledStudent,
  getAnnotatedFrameUrl,
  LectureSession,
  ManualReviewQueue,
  ProcessFrameResponse,
  RecordedVideoItem,
  SessionBehaviourSummary,
  setAuthToken,
  Student,
} from '../api';
import { NavPageKey } from '../types/navigation';

export type LiveCameraStatus = 'idle' | 'starting' | 'active' | 'paused';

export interface OverrideTarget {
  student_id: string;
  student_name: string;
  roll_number: string;
  status: string;
  verified_presence_minutes: number;
  presence_percentage: number;
  arrival_time: string | null;
  departure_time: string | null;
}

export interface SeatAssignmentMap {
  [studentId: string]: {
    row_number: number;
    bench_number: number;
    position: 'left' | 'center' | 'right';
  };
}

export interface AuthUserProfile {
  user_id: string;
  email: string;
  full_name: string;
  role: string;
}

const STORAGE_TEACHER_NAME = 'classroomai_teacher_name';
const STORAGE_AUTH_TOKEN = 'classroomai_auth_token';
const STORAGE_AUTH_USER = 'classroomai_auth_user';
const STORAGE_SEATING_PREFIX = 'classroomai_seating_';

function readStoredTeacherName(): string {
  try {
    return localStorage.getItem(STORAGE_TEACHER_NAME) || 'Teacher';
  } catch {
    return 'Teacher';
  }
}

function readStoredAuth(): { token: string | null; user: AuthUserProfile | null } {
  try {
    const token = localStorage.getItem(STORAGE_AUTH_TOKEN);
    const rawUser = localStorage.getItem(STORAGE_AUTH_USER);
    const user = rawUser ? (JSON.parse(rawUser) as AuthUserProfile) : null;
    if (token) setAuthToken(token);
    return { token, user };
  } catch {
    return { token: null, user: null };
  }
}

export function loadStoredSeatingMap(classroomId: string): SeatAssignmentMap {
  if (!classroomId) return {};
  try {
    const raw = localStorage.getItem(`${STORAGE_SEATING_PREFIX}${classroomId}`);
    return raw ? (JSON.parse(raw) as SeatAssignmentMap) : {};
  } catch {
    return {};
  }
}

export function saveStoredSeatingMap(classroomId: string, map: SeatAssignmentMap) {
  if (!classroomId) return;
  try {
    localStorage.setItem(`${STORAGE_SEATING_PREFIX}${classroomId}`, JSON.stringify(map));
  } catch {
    // ignore storage errors
  }
}

interface ClassroomContextValue {
  activePage: NavPageKey;
  setActivePage: (page: NavPageKey) => void;

  loading: boolean;
  sessionLoading: boolean;
  actionLoading: boolean;
  pendingAction: string | null;
  isActionPending: (key: string) => boolean;
  error: string | null;
  setError: (err: string | null) => void;
  clearError: () => void;

  classrooms: Classroom[];
  selectedClassroomId: string;
  setSelectedClassroomId: (id: string) => void;
  selectedClassroom: Classroom | null;

  allStudents: Student[];
  enrolledStudents: EnrolledStudent[];
  seatingVersion: number;
  sessions: LectureSession[];
  selectedSessionId: string;
  setSelectedSessionId: (id: string) => void;
  selectedSession: LectureSession | null;
  recordedVideos: RecordedVideoItem[];

  attendance: AttendanceRecordItem[];
  combinedAttendanceRows: AttendanceRecordItem[];
  reviewQueue: ManualReviewQueue | null;
  auditLogs: AuditLogEntry[];
  behaviourSummary: SessionBehaviourSummary | null;

  attendanceStats: {
    totalCount: number;
    presentCount: number;
    reviewCount: number;
    belowCount: number;
    classAvgPct: number;
  };

  liveCamStatus: LiveCameraStatus;
  liveStream: MediaStream | null;
  latestFrame: ProcessFrameResponse | null;
  estimatedFps: number;
  liveCamError: string | null;
  startLiveCamera: () => Promise<void>;
  pauseLiveCamera: () => void;
  resumeLiveCamera: () => void;
  stopLiveCamera: () => void;

  videoStatusMsg: string | null;
  clearVideoStatusMsg: () => void;
  uploadedVideoUrl: string | null;
  uploadedVideoName: string | null;
  clearUploadedVideo: () => void;
  annotatedFrameUrl: string | null;
  videoTimeline: ProcessFrameResponse[];
  replayIndex: number;
  setReplayIndex: (index: number) => void;
  replayPlaying: boolean;
  setReplayPlaying: (playing: boolean) => void;
  videoProgress: { processed: number; total: number | null } | null;
  clearAnnotatedPreview: () => void;

  teacherName: string;
  setTeacherName: (name: string) => void;
  authUser: AuthUserProfile | null;
  signIn: (email: string, password: string) => Promise<void>;
  registerTeacher: (email: string, password: string, fullName: string) => Promise<void>;
  signOut: () => void;

  overrideTarget: OverrideTarget | null;
  openOverrideModal: (target: OverrideTarget) => void;
  closeOverrideModal: () => void;
  submitManualOverride: (newStatus: 'PRESENT' | 'BELOW_REQUIRED_ATTENDANCE', reason: string) => Promise<void>;

  refreshAll: () => Promise<void>;
  refreshRecordedVideos: () => Promise<void>;
  startLecture: (subjectTitle: string, durationMinutes: number) => Promise<LectureSession | null>;
  stopLecture: () => Promise<void>;
  processVideoSource: (sourcePath: string, maxFrames: number) => Promise<void>;
  uploadVideoFile: (file: File, maxFrames: number) => Promise<void>;
  confirmTrack: (trackId: number, studentId: string) => Promise<void>;
  createClassroom: (payload: { name: string; room_number: string; camera_source?: string; total_capacity?: number }) => Promise<void>;
  createAndEnrollStudent: (payload: {
    roll_number: string;
    full_name: string;
    email?: string;
    consent_given: boolean;
    alternative_attendance_mode?: string;
    photo?: File | null;
  }) => Promise<void>;
  enrollExistingStudent: (studentId: string) => Promise<void>;
  toggleStudentConsent: (student: Student) => Promise<{ purged_embeddings?: number } | null>;
  enrollStudentFacePhoto: (studentId: string, file: File) => Promise<void>;
  assignStudentSeat: (
    classroomId: string,
    studentId: string,
    row_number: number,
    bench_number: number,
    position: 'left' | 'center' | 'right'
  ) => Promise<void>;
}

const ClassroomContext = createContext<ClassroomContextValue | null>(null);

export const ClassroomProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const initialAuth = useMemo(() => readStoredAuth(), []);
  const [activePage, setActivePage] = useState<NavPageKey>('overview');

  const [loading, setLoading] = useState(true);
  const [sessionLoading, setSessionLoading] = useState(false);
  const [pendingAction, setPendingAction] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [classrooms, setClassrooms] = useState<Classroom[]>([]);
  const [selectedClassroomId, setSelectedClassroomId] = useState('');
  const [allStudents, setAllStudents] = useState<Student[]>([]);
  const [enrolledStudents, setEnrolledStudents] = useState<EnrolledStudent[]>([]);
  const [seatingVersion, setSeatingVersion] = useState(0);
  const [sessions, setSessions] = useState<LectureSession[]>([]);
  const [selectedSessionId, setSelectedSessionId] = useState('');
  const [recordedVideos, setRecordedVideos] = useState<RecordedVideoItem[]>([]);

  const [attendance, setAttendance] = useState<AttendanceRecordItem[]>([]);
  const [reviewQueue, setReviewQueue] = useState<ManualReviewQueue | null>(null);
  const [auditLogs, setAuditLogs] = useState<AuditLogEntry[]>([]);
  const [behaviourSummary, setBehaviourSummary] = useState<SessionBehaviourSummary | null>(null);

  const [videoStatusMsg, setVideoStatusMsg] = useState<string | null>(null);
  const [uploadedVideoUrl, setUploadedVideoUrl] = useState<string | null>(null);
  const [uploadedVideoName, setUploadedVideoName] = useState<string | null>(null);
  const uploadedVideoUrlRef = useRef<string | null>(null);
  const [annotatedFrameUrl, setAnnotatedFrameUrl] = useState<string | null>(null);
  const [videoTimeline, setVideoTimeline] = useState<ProcessFrameResponse[]>([]);
  const [replayIndex, setReplayIndex] = useState(0);
  const [replayPlaying, setReplayPlaying] = useState(false);
  const [videoProgress, setVideoProgress] = useState<{ processed: number; total: number | null } | null>(null);
  const isVideoProcessingRef = useRef(false);
  const [overrideTarget, setOverrideTarget] = useState<OverrideTarget | null>(null);

  const [teacherName, setTeacherNameState] = useState<string>(() =>
    initialAuth.user?.full_name || readStoredTeacherName()
  );
  const [authUser, setAuthUser] = useState<AuthUserProfile | null>(initialAuth.user);

  const [liveCamStatus, setLiveCamStatus] = useState<LiveCameraStatus>('idle');
  const [liveStream, setLiveStream] = useState<MediaStream | null>(null);
  const [latestFrame, setLatestFrame] = useState<ProcessFrameResponse | null>(null);
  const [estimatedFps, setEstimatedFps] = useState(0);
  const [liveCamError, setLiveCamError] = useState<string | null>(null);

  const streamRef = useRef<MediaStream | null>(null);
  const captureVideoRef = useRef<HTMLVideoElement | null>(null);
  const captureCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const camStatusRef = useRef<LiveCameraStatus>('idle');
  const loopTimerRef = useRef<number | null>(null);
  const frameAbortRef = useRef<AbortController | null>(null);
  const sessionGenerationRef = useRef(0);
  const activeSessionIdForCamRef = useRef('');
  const lastFrameCompletedAtRef = useRef<number | null>(null);

  const actionLoading = pendingAction !== null;
  const isActionPending = useCallback((key: string) => pendingAction === key, [pendingAction]);

  const selectedClassroom = useMemo(
    () => classrooms.find((c) => c.id === selectedClassroomId) || null,
    [classrooms, selectedClassroomId]
  );

  const selectedSession = useMemo(
    () => sessions.find((s) => s.id === selectedSessionId) || null,
    [sessions, selectedSessionId]
  );

  const setTeacherName = useCallback((name: string) => {
    setTeacherNameState(name);
    try {
      localStorage.setItem(STORAGE_TEACHER_NAME, name);
    } catch {
      // ignore
    }
  }, []);

  const applyAuthTokenResponse = useCallback(
    (res: AuthTokenResponse) => {
      const profile: AuthUserProfile = {
        user_id: res.user_id,
        email: res.email,
        full_name: res.full_name,
        role: res.role,
      };
      setAuthToken(res.access_token);
      setAuthUser(profile);
      setTeacherName(res.full_name);
      try {
        localStorage.setItem(STORAGE_AUTH_TOKEN, res.access_token);
        localStorage.setItem(STORAGE_AUTH_USER, JSON.stringify(profile));
      } catch {
        // ignore
      }
    },
    [setTeacherName]
  );

  const signIn = useCallback(
    async (email: string, password: string) => {
      const res = await api.login({ email, password });
      applyAuthTokenResponse(res);
    },
    [applyAuthTokenResponse]
  );

  const registerTeacher = useCallback(
    async (email: string, password: string, fullName: string) => {
      const res = await api.register({ email, password, full_name: fullName, role: 'teacher' });
      applyAuthTokenResponse(res);
    },
    [applyAuthTokenResponse]
  );

  const signOut = useCallback(() => {
    setAuthToken(null);
    setAuthUser(null);
    try {
      localStorage.removeItem(STORAGE_AUTH_TOKEN);
      localStorage.removeItem(STORAGE_AUTH_USER);
    } catch {
      // ignore
    }
  }, []);

  const clearError = useCallback(() => setError(null), []);
  const clearVideoStatusMsg = useCallback(() => setVideoStatusMsg(null), []);
  const clearUploadedVideo = useCallback(() => {
    if (uploadedVideoUrlRef.current) {
      URL.revokeObjectURL(uploadedVideoUrlRef.current);
      uploadedVideoUrlRef.current = null;
    }
    setUploadedVideoUrl(null);
    setUploadedVideoName(null);
  }, []);

  const clearAnnotatedPreview = useCallback(() => {
    setReplayPlaying(false);
    setReplayIndex(0);
    setVideoTimeline([]);
    setAnnotatedFrameUrl(null);
    setVideoProgress(null);
    if (!streamRef.current) {
      setLatestFrame(null);
      setEstimatedFps(0);
    }
    clearUploadedVideo();
  }, [clearUploadedVideo]);

  const loadBaseData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [clsList, stuList, recList] = await Promise.all([
        api.listClassrooms(),
        api.listStudents(),
        api.listRecordedVideos(),
      ]);
      setClassrooms(clsList);
      setAllStudents(stuList);
      setRecordedVideos(recList);
      setSelectedClassroomId((prev) =>
        prev && clsList.some((c) => c.id === prev) ? prev : clsList[0]?.id || ''
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Backend unavailable — ensure FastAPI is running.');
    } finally {
      setLoading(false);
    }
  }, []);

  const loadClassroomData = useCallback(async (classroomId: string) => {
    if (!classroomId) {
      setEnrolledStudents([]);
      setSessions([]);
      setSelectedSessionId('');
      return;
    }
    try {
      const [enrolled, sessList, dbSeating] = await Promise.all([
        api.listClassroomStudents(classroomId),
        api.listSessions(classroomId),
        api.listSeating(classroomId).catch(() => null),
      ]);
      setEnrolledStudents(enrolled);
      setSessions(sessList);
      if (dbSeating && dbSeating.length > 0) {
        const merged: SeatAssignmentMap = { ...loadStoredSeatingMap(classroomId) };
        for (const item of dbSeating) {
          const pos =
            item.position === 'center' || item.position === 'right' ? item.position : 'left';
          merged[item.student_id] = {
            row_number: item.row_number,
            bench_number: item.bench_number,
            position: pos,
          };
        }
        saveStoredSeatingMap(classroomId, merged);
        setSeatingVersion((v) => v + 1);
      }
      setSelectedSessionId((prev) => {
        if (prev && sessList.some((s) => s.id === prev)) return prev;
        const active = sessList.find((s) => s.status === 'ACTIVE');
        return active?.id || sessList[0]?.id || '';
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load classroom details.');
    }
  }, []);

  const loadSessionData = useCallback(async (sessionId: string, signal?: AbortSignal) => {
    if (!sessionId) {
      setAttendance([]);
      setReviewQueue(null);
      setAuditLogs([]);
      setBehaviourSummary(null);
      return;
    }
    try {
      const [att, rev, aud, beh] = await Promise.all([
        api.getSessionAttendance(sessionId, signal),
        api.getManualReviewQueue(sessionId, signal).catch(() => null),
        api.getSessionAuditLog(sessionId, signal),
        api.getSessionBehaviour(sessionId, signal),
      ]);
      if (signal?.aborted) return;
      setAttendance(att);
      setReviewQueue(rev);
      setAuditLogs(aud);
      setBehaviourSummary(beh);
    } catch (err) {
      if (signal?.aborted) return;
      setError(err instanceof Error ? err.message : 'Failed to load session records.');
    }
  }, []);

  const refreshRecordedVideos = useCallback(async () => {
    try {
      const list = await api.listRecordedVideos();
      setRecordedVideos(list);
    } catch {
      // ignore
    }
  }, []);

  const refreshAll = useCallback(async () => {
    await loadBaseData();
    if (selectedClassroomId) {
      await loadClassroomData(selectedClassroomId);
    }
    if (selectedSessionId) {
      setSessionLoading(true);
      try {
        await loadSessionData(selectedSessionId);
      } finally {
        setSessionLoading(false);
      }
    }
  }, [loadBaseData, loadClassroomData, loadSessionData, selectedClassroomId, selectedSessionId]);

  useEffect(() => {
    loadBaseData();
  }, [loadBaseData]);

  useEffect(() => {
    loadClassroomData(selectedClassroomId);
  }, [selectedClassroomId, loadClassroomData]);

  useEffect(() => {
    const controller = new AbortController();
    setSessionLoading(true);
    loadSessionData(selectedSessionId, controller.signal).finally(() => {
      if (!controller.signal.aborted) {
        setSessionLoading(false);
      }
    });
    return () => controller.abort();
  }, [selectedSessionId, loadSessionData]);

  const activeSessionId = selectedSession?.status === 'ACTIVE' ? selectedSession.id : '';
  useEffect(() => {
    if (!activeSessionId) return;

    let cancelled = false;
    let timerId: number | null = null;
    let currentAbort: AbortController | null = null;

    const scheduleNext = () => {
      if (cancelled) return;
      timerId = window.setTimeout(runPoll, 5000);
    };

    const runPoll = async () => {
      if (cancelled) return;
      if (document.visibilityState === 'hidden') {
        scheduleNext();
        return;
      }
      currentAbort?.abort();
      currentAbort = new AbortController();
      await loadSessionData(activeSessionId, currentAbort.signal);
      if (!cancelled) {
        scheduleNext();
      }
    };

    const handleVisibility = () => {
      if (document.visibilityState === 'visible' && !cancelled) {
        if (timerId !== null) {
          window.clearTimeout(timerId);
          timerId = null;
        }
        runPoll();
      }
    };

    document.addEventListener('visibilitychange', handleVisibility);
    scheduleNext();

    return () => {
      cancelled = true;
      if (timerId !== null) window.clearTimeout(timerId);
      currentAbort?.abort();
      document.removeEventListener('visibilitychange', handleVisibility);
    };
  }, [activeSessionId, loadSessionData]);

  const clearLoopTimer = useCallback(() => {
    if (loopTimerRef.current !== null) {
      window.clearTimeout(loopTimerRef.current);
      loopTimerRef.current = null;
    }
  }, []);

  const stopLiveCamera = useCallback(() => {
    sessionGenerationRef.current += 1;
    camStatusRef.current = 'idle';
    setLiveCamStatus('idle');
    clearLoopTimer();
    frameAbortRef.current?.abort();
    frameAbortRef.current = null;
    activeSessionIdForCamRef.current = '';
    lastFrameCompletedAtRef.current = null;
    setEstimatedFps(0);
    setLatestFrame(null);

    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => {
        track.onended = null;
        track.stop();
      });
      streamRef.current = null;
    }
    setLiveStream(null);

    if (captureVideoRef.current) {
      captureVideoRef.current.pause();
      captureVideoRef.current.srcObject = null;
    }
  }, [clearLoopTimer]);

  useEffect(() => {
    if (
      camStatusRef.current !== 'idle' &&
      (!selectedSession || selectedSession.status !== 'ACTIVE' || selectedSession.id !== activeSessionIdForCamRef.current)
    ) {
      stopLiveCamera();
    }
  }, [selectedSession, stopLiveCamera]);

  useEffect(() => {
    return () => {
      stopLiveCamera();
      clearUploadedVideo();
    };
  }, [clearUploadedVideo, stopLiveCamera]);

  useEffect(() => {
    clearAnnotatedPreview();
  }, [clearAnnotatedPreview, selectedSessionId]);

  useEffect(() => {
    const isActive = selectedSession?.status === 'ACTIVE';
    if (!selectedSessionId || !isActive || liveStream || isVideoProcessingRef.current) {
      return;
    }
    const controller = new AbortController();
    (async () => {
      try {
        const state = await api.getLatestFrameState(selectedSessionId, controller.signal);
        if (controller.signal.aborted || isVideoProcessingRef.current || streamRef.current) return;
        if (state.has_image && state.latest_frame) {
          setLatestFrame(state.latest_frame);
          setAnnotatedFrameUrl(getAnnotatedFrameUrl(selectedSessionId, state.latest_frame.frame_idx));
          if (state.available_frames.length > 0) {
            const timeline = await api.getVideoFramesTimeline(selectedSessionId, controller.signal);
            if (!controller.signal.aborted && timeline.frames.length > 0 && !streamRef.current) {
              setVideoTimeline(timeline.frames);
              setReplayIndex(Math.max(0, timeline.frames.length - 1));
            }
          }
        }
      } catch {
        // ignore abort or transient preview fetch errors
      }
    })();
    return () => controller.abort();
  }, [liveStream, selectedSession?.status, selectedSessionId]);

  useEffect(() => {
    if (!replayPlaying || videoTimeline.length <= 1 || liveStream) return;
    const timer = window.setInterval(() => {
      setReplayIndex((prev) => (prev + 1) % videoTimeline.length);
    }, 220);
    return () => window.clearInterval(timer);
  }, [liveStream, replayPlaying, videoTimeline.length]);

  useEffect(() => {
    if (liveStream || videoTimeline.length === 0 || !selectedSessionId) return;
    const safeIdx = Math.min(Math.max(0, replayIndex), videoTimeline.length - 1);
    const frame = videoTimeline[safeIdx];
    if (!frame) return;
    setLatestFrame(frame);
    setAnnotatedFrameUrl(getAnnotatedFrameUrl(selectedSessionId, frame.frame_idx));
    setEstimatedFps(frame.latency_ms > 0 ? Math.round((1000 / frame.latency_ms) * 10) / 10 : 5);

    const nextIdx = (safeIdx + 1) % videoTimeline.length;
    const nextFrame = videoTimeline[nextIdx];
    if (nextFrame) {
      const preloadImg = new Image();
      preloadImg.src = getAnnotatedFrameUrl(selectedSessionId, nextFrame.frame_idx);
    }
  }, [liveStream, replayIndex, selectedSessionId, videoTimeline]);

  const scheduleFrameLoop = useCallback(
    (generation: number, sessionId: string) => {
      clearLoopTimer();
      const tick = async () => {
        if (
          camStatusRef.current !== 'active' ||
          sessionGenerationRef.current !== generation ||
          !captureVideoRef.current
        ) {
          return;
        }

        const activeTracks = streamRef.current?.getVideoTracks() || [];
        if (activeTracks.length === 0 || activeTracks.every((t) => t.readyState !== 'live')) {
          const msg = 'Built-in webcam disconnected during monitoring.';
          setLiveCamError(msg);
          setError(msg);
          stopLiveCamera();
          return;
        }

        const video = captureVideoRef.current;
        if (video.readyState >= 2 && video.videoWidth > 0 && video.videoHeight > 0) {
          if (!captureCanvasRef.current) {
            captureCanvasRef.current = document.createElement('canvas');
          }
          const canvas = captureCanvasRef.current;
          const maxCaptureW = 960;
          const captureScale = video.videoWidth > maxCaptureW ? maxCaptureW / video.videoWidth : 1;
          const targetW = Math.max(1, Math.round(video.videoWidth * captureScale));
          const targetH = Math.max(1, Math.round(video.videoHeight * captureScale));
          if (canvas.width !== targetW) canvas.width = targetW;
          if (canvas.height !== targetH) canvas.height = targetH;
          const ctx = canvas.getContext('2d');

          if (ctx) {
            ctx.drawImage(video, 0, 0, targetW, targetH);
            const blob = await new Promise<Blob | null>((resolve) =>
              canvas.toBlob((b) => resolve(b), 'image/jpeg', 0.75)
            );

            if (
              blob &&
              camStatusRef.current === 'active' &&
              sessionGenerationRef.current === generation
            ) {
              const abortCtrl = new AbortController();
              frameAbortRef.current = abortCtrl;
              try {
                const res = await api.processSessionFrame(
                  sessionId,
                  blob,
                  Date.now() / 1000,
                  abortCtrl.signal
                );
                if (
                  camStatusRef.current === 'active' &&
                  sessionGenerationRef.current === generation
                ) {
                  const now = performance.now();
                  if (lastFrameCompletedAtRef.current !== null) {
                    const deltaSec = (now - lastFrameCompletedAtRef.current) / 1000;
                    if (deltaSec > 0) {
                      setEstimatedFps(Math.round((1 / deltaSec) * 10) / 10);
                    }
                  }
                  lastFrameCompletedAtRef.current = now;
                  setLatestFrame(res);
                  setLiveCamError(null);
                }
              } catch (err) {
                if (abortCtrl.signal.aborted) return;
                const message = err instanceof Error ? err.message : 'Frame analysis error';
                setLiveCamError(message);
                setError(message);
                stopLiveCamera();
                return;
              }
            }
          }
        }

        if (
          camStatusRef.current === 'active' &&
          sessionGenerationRef.current === generation
        ) {
          loopTimerRef.current = window.setTimeout(tick, 80);
        }
      };

      loopTimerRef.current = window.setTimeout(tick, 80);
    },
    [clearLoopTimer, stopLiveCamera]
  );

  const startLiveCamera = useCallback(async () => {
    if (!selectedSession || selectedSession.status !== 'ACTIVE') {
      setLiveCamError('Start an active lecture session first.');
      return;
    }
    setError(null);
    setLiveCamError(null);
    clearAnnotatedPreview();

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      const msg = 'Browser camera unavailable. Use localhost or HTTPS.';
      setLiveCamError(msg);
      setError(msg);
      return;
    }

    stopLiveCamera();
    const generation = sessionGenerationRef.current + 1;
    sessionGenerationRef.current = generation;
    camStatusRef.current = 'starting';
    setLiveCamStatus('starting');
    activeSessionIdForCamRef.current = selectedSession.id;

    try {
      let stream: MediaStream;
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 1280 }, height: { ideal: 720 } },
          audio: false,
        });
      } catch (constraintErr) {
        if (
          constraintErr instanceof DOMException &&
          (constraintErr.name === 'OverconstrainedError' ||
            constraintErr.name === 'ConstraintNotSatisfiedError')
        ) {
          stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
        } else {
          throw constraintErr;
        }
      }

      if (sessionGenerationRef.current !== generation) {
        stream.getTracks().forEach((t) => {
          t.onended = null;
          t.stop();
        });
        return;
      }

      stream.getVideoTracks().forEach((track) => {
        track.onended = () => {
          if (streamRef.current !== stream || sessionGenerationRef.current !== generation) return;
          const msg = 'Built-in webcam disconnected during monitoring.';
          setLiveCamError(msg);
          setError(msg);
          stopLiveCamera();
        };
      });

      if (!captureVideoRef.current) {
        const hiddenVideo = document.createElement('video');
        hiddenVideo.muted = true;
        hiddenVideo.playsInline = true;
        hiddenVideo.autoplay = true;
        captureVideoRef.current = hiddenVideo;
      }

      captureVideoRef.current.srcObject = stream;
      await captureVideoRef.current.play().catch(() => {});

      streamRef.current = stream;
      setLiveStream(stream);
      camStatusRef.current = 'active';
      setLiveCamStatus('active');
      scheduleFrameLoop(generation, selectedSession.id);
    } catch (err) {
      let msg = 'Camera permission denied.';
      if (err instanceof DOMException) {
        if (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError') {
          msg = 'Built-in camera permission denied. Allow camera access in your browser site settings.';
        } else if (err.name === 'NotFoundError' || err.name === 'DevicesNotFoundError') {
          msg = 'No built-in laptop camera detected.';
        } else if (err.name === 'NotReadableError' || err.name === 'TrackStartError') {
          msg = 'Built-in camera is busy in another application.';
        } else if (err.message) {
          msg = err.message;
        }
      } else if (err instanceof Error) {
        msg = err.message;
      }
      setLiveCamError(msg);
      setError(msg);
      stopLiveCamera();
    }
  }, [clearAnnotatedPreview, scheduleFrameLoop, selectedSession, stopLiveCamera]);

  const pauseLiveCamera = useCallback(() => {
    if (camStatusRef.current !== 'active') return;
    sessionGenerationRef.current += 1;
    camStatusRef.current = 'paused';
    setLiveCamStatus('paused');
    clearLoopTimer();
    frameAbortRef.current?.abort();
    frameAbortRef.current = null;
    lastFrameCompletedAtRef.current = null;
    setEstimatedFps(0);
  }, [clearLoopTimer]);

  const resumeLiveCamera = useCallback(() => {
    if (camStatusRef.current !== 'paused' || !streamRef.current || !activeSessionIdForCamRef.current) {
      return;
    }
    const generation = sessionGenerationRef.current + 1;
    sessionGenerationRef.current = generation;
    camStatusRef.current = 'active';
    setLiveCamStatus('active');
    setLiveCamError(null);
    scheduleFrameLoop(generation, activeSessionIdForCamRef.current);
  }, [scheduleFrameLoop]);

  const startLecture = useCallback(
    async (subjectTitle: string, durationMinutes: number): Promise<LectureSession | null> => {
      if (!selectedClassroomId) return null;
      setPendingAction('startLecture');
      setError(null);
      setVideoStatusMsg(null);
      try {
        const created = await api.startSession({
          classroom_id: selectedClassroomId,
          subject_title: subjectTitle.trim() || `${selectedClassroom?.name || 'Lecture'} Session`,
          duration_minutes: Math.max(1, Number(durationMinutes) || 60),
        });
        await loadClassroomData(selectedClassroomId);
        setSelectedSessionId(created.id);
        await loadSessionData(created.id);
        return created;
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to start lecture.');
        return null;
      } finally {
        setPendingAction(null);
      }
    },
    [loadClassroomData, loadSessionData, selectedClassroom?.name, selectedClassroomId]
  );

  const stopLecture = useCallback(async () => {
    if (!selectedSessionId) return;
    stopLiveCamera();
    clearAnnotatedPreview();
    setPendingAction('stopLecture');
    setError(null);
    try {
      await api.stopSession(selectedSessionId);
      clearUploadedVideo();
      await loadClassroomData(selectedClassroomId);
      await loadSessionData(selectedSessionId);
      await refreshRecordedVideos();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to stop lecture.');
    } finally {
      setPendingAction(null);
    }
  }, [clearAnnotatedPreview, clearUploadedVideo, loadClassroomData, loadSessionData, refreshRecordedVideos, selectedClassroomId, selectedSessionId, stopLiveCamera]);

  const runVideoProcessingWithPolling = useCallback(
    async (
      sessionId: string,
      maxFrames: number,
      preserveUploadedFile: boolean,
      taskFn: () => Promise<{ session_id: string; frames_processed: number; latest_frame?: ProcessFrameResponse | null }>
    ) => {
      stopLiveCamera();
      setReplayPlaying(false);
      setReplayIndex(0);
      setVideoTimeline([]);
      setAnnotatedFrameUrl(null);
      setLatestFrame(null);
      setEstimatedFps(0);
      if (!preserveUploadedFile) {
        clearUploadedVideo();
      }
      isVideoProcessingRef.current = true;
      setVideoProgress({ processed: 0, total: maxFrames });

      let pollingCancelled = false;
      let pollTimer: number | null = null;
      const pollState: { abort: AbortController | null } = { abort: null };
      let lastSeenFrameIdx = -1;
      let lastFrameTime = performance.now();

      const schedulePoll = () => {
        if (pollingCancelled) return;
        pollTimer = window.setTimeout(runPoll, 500);
      };

      const runPoll = async () => {
        if (pollingCancelled) return;
        pollState.abort?.abort();
        const ctrl = new AbortController();
        pollState.abort = ctrl;
        try {
          const state = await api.getLatestFrameState(sessionId, ctrl.signal);
          if (pollingCancelled) return;
          setVideoProgress({ processed: state.frames_processed, total: state.total_frames });
          if (state.frames_processed > 0) {
            setVideoStatusMsg(
              `Processing frame ${state.frames_processed}${state.total_frames ? ` of ${state.total_frames}` : ''}...`
            );
          }
          if (state.latest_frame && state.latest_frame.frame_idx !== lastSeenFrameIdx) {
            const now = performance.now();
            if (lastSeenFrameIdx !== -1) {
              const dt = (now - lastFrameTime) / 1000;
              if (dt > 0) setEstimatedFps(Math.round((1 / dt) * 10) / 10);
            }
            lastFrameTime = now;
            lastSeenFrameIdx = state.latest_frame.frame_idx;
            setLatestFrame(state.latest_frame);
            if (state.has_image) {
              setAnnotatedFrameUrl(getAnnotatedFrameUrl(sessionId, state.latest_frame.frame_idx));
            }
            if (state.frames_processed % 5 === 0) {
              void loadSessionData(sessionId);
            }
          }
        } catch {
          // ignore transient poll errors while video processing runs
        } finally {
          if (!pollingCancelled) {
            schedulePoll();
          }
        }
      };

      pollTimer = window.setTimeout(runPoll, 350);

      try {
        const res = await taskFn();
        pollingCancelled = true;
        if (pollTimer !== null) window.clearTimeout(pollTimer);
        pollState.abort?.abort();

        try {
          const timeline = await api.getVideoFramesTimeline(sessionId);
          if (timeline.frames.length > 0) {
            setVideoTimeline(timeline.frames);
            setReplayIndex(0);
            setReplayPlaying(timeline.frames.length > 1);
            setLatestFrame(timeline.frames[0]);
            setAnnotatedFrameUrl(getAnnotatedFrameUrl(sessionId, timeline.frames[0].frame_idx));
          } else if (res.latest_frame) {
            setLatestFrame(res.latest_frame);
            setAnnotatedFrameUrl(getAnnotatedFrameUrl(sessionId, res.latest_frame.frame_idx));
          }
        } catch {
          if (res.latest_frame) {
            setLatestFrame(res.latest_frame);
            setAnnotatedFrameUrl(getAnnotatedFrameUrl(sessionId, res.latest_frame.frame_idx));
          }
        }

        await loadSessionData(sessionId);
        return res;
      } finally {
        pollingCancelled = true;
        if (pollTimer !== null) window.clearTimeout(pollTimer);
        pollState.abort?.abort();
        isVideoProcessingRef.current = false;
        setVideoProgress(null);
      }
    },
    [clearUploadedVideo, loadSessionData, stopLiveCamera]
  );

  const processVideoSource = useCallback(
    async (sourcePath: string, maxFrames: number) => {
      if (!selectedSessionId) return;
      setPendingAction('processVideo');
      setError(null);
      setVideoStatusMsg('Starting video analysis...');
      const cleanedSource = sourcePath.trim().replace(/^["']+|["']+$/g, '');
      const targetFrames = Math.max(1, Number(maxFrames) || 30);
      try {
        const res = await runVideoProcessingWithPolling(selectedSessionId, targetFrames, false, () =>
          api.processSessionVideo(selectedSessionId, cleanedSource || undefined, targetFrames)
        );
        setVideoStatusMsg(
          `Processed ${res.frames_processed} frames. Playing analyzed preview — click Stop Lecture to save the annotated MP4 to Reports.`
        );
      } catch (err) {
        setVideoStatusMsg(null);
        const rawMsg = err instanceof Error ? err.message : 'Failed to process source.';
        if (!sourcePath.trim() && rawMsg.startsWith('Unable to open video source:')) {
          setError(
            `${rawMsg} — enter a local video file path or use Upload Video (click Stop Lecture to view annotated recordings in Reports).`
          );
        } else {
          setError(rawMsg);
        }
      } finally {
        setPendingAction(null);
      }
    },
    [runVideoProcessingWithPolling, selectedSessionId]
  );

  const uploadVideoFile = useCallback(
    async (file: File, maxFrames: number) => {
      if (!selectedSessionId) return;
      setPendingAction('uploadVideo');
      setError(null);
      setVideoStatusMsg(`Uploading and analyzing ${file.name}...`);
      clearUploadedVideo();
      const previewUrl = URL.createObjectURL(file);
      uploadedVideoUrlRef.current = previewUrl;
      setUploadedVideoUrl(previewUrl);
      setUploadedVideoName(file.name);
      const targetFrames = Math.max(1, Number(maxFrames) || 30);
      try {
        const res = await runVideoProcessingWithPolling(selectedSessionId, targetFrames, true, () =>
          api.uploadSessionVideo(selectedSessionId, file, targetFrames)
        );
        setVideoStatusMsg(
          `Processed ${res.frames_processed} frames from ${file.name}. Playing analyzed preview — click Stop Lecture to save the annotated MP4 to Reports.`
        );
      } catch (err) {
        setVideoStatusMsg(null);
        setError(err instanceof Error ? err.message : 'Failed to upload video.');
      } finally {
        setPendingAction(null);
      }
    },
    [clearUploadedVideo, runVideoProcessingWithPolling, selectedSessionId]
  );

  const confirmTrack = useCallback(
    async (trackId: number, studentId: string) => {
      if (!selectedSessionId) return;
      setPendingAction(`confirmTrack:${trackId}`);
      setError(null);
      try {
        await api.confirmTrackIdentity(selectedSessionId, trackId, studentId);
        await loadSessionData(selectedSessionId);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to confirm track.');
      } finally {
        setPendingAction(null);
      }
    },
    [loadSessionData, selectedSessionId]
  );

  const openOverrideModal = useCallback((target: OverrideTarget) => {
    setOverrideTarget(target);
  }, []);

  const closeOverrideModal = useCallback(() => {
    setOverrideTarget(null);
  }, []);

  const submitManualOverride = useCallback(
    async (newStatus: 'PRESENT' | 'BELOW_REQUIRED_ATTENDANCE', reason: string) => {
      if (!overrideTarget || !selectedSessionId || !reason.trim()) return;
      setPendingAction('override');
      setError(null);
      try {
        await api.overrideAttendance(
          selectedSessionId,
          {
            student_id: overrideTarget.student_id,
            new_status: newStatus,
            reason: reason.trim(),
          },
          teacherName.trim() || 'Teacher'
        );
        setOverrideTarget(null);
        await loadSessionData(selectedSessionId);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to apply override.');
      } finally {
        setPendingAction(null);
      }
    },
    [loadSessionData, overrideTarget, selectedSessionId, teacherName]
  );

  const createClassroom = useCallback(
    async (payload: { name: string; room_number: string; camera_source?: string; total_capacity?: number }) => {
      setPendingAction('createClassroom');
      setError(null);
      try {
        const created = await api.createClassroom(payload);
        await loadBaseData();
        setSelectedClassroomId(created.id);
        await loadClassroomData(created.id);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to create classroom.');
        throw err;
      } finally {
        setPendingAction(null);
      }
    },
    [loadBaseData, loadClassroomData]
  );

  const createAndEnrollStudent = useCallback(
    async (payload: {
      roll_number: string;
      full_name: string;
      email?: string;
      consent_given: boolean;
      alternative_attendance_mode?: string;
      photo?: File | null;
    }) => {
      setPendingAction('createStudent');
      setError(null);
      try {
        const created = await api.createStudent({
          roll_number: payload.roll_number.trim(),
          full_name: payload.full_name.trim(),
          email: payload.email?.trim() || undefined,
          consent_given: payload.consent_given,
          alternative_attendance_mode: payload.alternative_attendance_mode || 'MANUAL_REVIEW',
        });
        if (selectedClassroomId) {
          await api.enrollStudentInClassroom(selectedClassroomId, created.id);
        }
        if (payload.consent_given && payload.photo) {
          await api.enrollStudentFace(created.id, payload.photo);
        }
        await loadBaseData();
        if (selectedClassroomId) {
          await loadClassroomData(selectedClassroomId);
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to create student.');
        throw err;
      } finally {
        setPendingAction(null);
      }
    },
    [loadBaseData, loadClassroomData, selectedClassroomId]
  );

  const enrollExistingStudent = useCallback(
    async (studentId: string) => {
      if (!selectedClassroomId) return;
      setPendingAction(`enroll:${studentId}`);
      setError(null);
      try {
        await api.enrollStudentInClassroom(selectedClassroomId, studentId);
        await loadClassroomData(selectedClassroomId);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to enroll student.');
      } finally {
        setPendingAction(null);
      }
    },
    [loadClassroomData, selectedClassroomId]
  );

  const toggleStudentConsent = useCallback(
    async (student: Student) => {
      setPendingAction(`consent:${student.id}`);
      setError(null);
      try {
        const res = await api.updateConsent(
          student.id,
          !student.consent_given,
          student.alternative_attendance_mode || 'MANUAL_REVIEW'
        );
        await loadBaseData();
        if (selectedClassroomId) {
          await loadClassroomData(selectedClassroomId);
        }
        return res;
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to update consent.');
        return null;
      } finally {
        setPendingAction(null);
      }
    },
    [loadBaseData, loadClassroomData, selectedClassroomId]
  );

  const enrollStudentFacePhoto = useCallback(
    async (studentId: string, file: File) => {
      setPendingAction(`face:${studentId}`);
      setError(null);
      try {
        await api.enrollStudentFace(studentId, file);
        await loadBaseData();
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'Face enrollment failed.';
        setError(msg);
        throw err;
      } finally {
        setPendingAction(null);
      }
    },
    [loadBaseData]
  );

  const assignStudentSeat = useCallback(
    async (
      classroomId: string,
      studentId: string,
      row_number: number,
      bench_number: number,
      position: 'left' | 'center' | 'right'
    ) => {
      setPendingAction(`seat:${studentId}`);
      setError(null);
      try {
        await api.assignSeating({
          classroom_id: classroomId,
          student_id: studentId,
          row_number,
          bench_number,
          position,
        });
        const current = loadStoredSeatingMap(classroomId);
        const cleaned: SeatAssignmentMap = {};
        for (const [sid, pos] of Object.entries(current)) {
          if (
            !(
              pos.row_number === row_number &&
              pos.bench_number === bench_number &&
              pos.position === position
            )
          ) {
            cleaned[sid] = pos;
          }
        }
        const updated: SeatAssignmentMap = {
          ...cleaned,
          [studentId]: { row_number, bench_number, position },
        };
        saveStoredSeatingMap(classroomId, updated);
        setSeatingVersion((v) => v + 1);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to assign seat.');
        throw err;
      } finally {
        setPendingAction(null);
      }
    },
    []
  );

  const combinedAttendanceRows = useMemo<AttendanceRecordItem[]>(() => {
    if (!selectedSessionId) return [];
    const byStudent = new Map(attendance.map((a) => [a.student_id, a]));
    const fallbackDuration = selectedSession?.duration_minutes ?? 60;
    return [
      ...attendance,
      ...enrolledStudents
        .filter((s) => !byStudent.has(s.id))
        .map((s) => ({
          id: `pending-${s.id}`,
          session_id: selectedSessionId,
          student_id: s.id,
          roll_number: s.roll_number,
          student_name: s.full_name,
          total_lecture_minutes: fallbackDuration,
          verified_presence_minutes: 0,
          uncertain_minutes: 0,
          presence_percentage: 0,
          status: 'BELOW_REQUIRED_ATTENDANCE',
          arrival_time: null,
          departure_time: null,
          manual_review_required: true,
          manual_override: false,
          audit_notes: 'No presence recorded',
        })),
    ];
  }, [attendance, enrolledStudents, selectedSession?.duration_minutes, selectedSessionId]);

  const attendanceStats = useMemo(() => {
    const totalCount = enrolledStudents.length || attendance.length;
    const presentCount = combinedAttendanceRows.filter((s) => s.status === 'PRESENT').length;
    const reviewCount = combinedAttendanceRows.filter(
      (s) => s.status === 'NEEDS_MANUAL_REVIEW' || s.manual_review_required
    ).length;
    const belowCount = combinedAttendanceRows.filter(
      (s) => s.status === 'BELOW_REQUIRED_ATTENDANCE'
    ).length;
    const classAvgPct =
      combinedAttendanceRows.length > 0
        ? Math.round(
            combinedAttendanceRows.reduce((acc, s) => acc + s.presence_percentage, 0) /
              combinedAttendanceRows.length
          )
        : 0;
    return { totalCount, presentCount, reviewCount, belowCount, classAvgPct };
  }, [attendance.length, combinedAttendanceRows, enrolledStudents.length]);

  const value: ClassroomContextValue = {
    activePage,
    setActivePage,
    loading,
    sessionLoading,
    actionLoading,
    pendingAction,
    isActionPending,
    error,
    setError,
    clearError,
    classrooms,
    selectedClassroomId,
    setSelectedClassroomId,
    selectedClassroom,
    allStudents,
    enrolledStudents,
    seatingVersion,
    sessions,
    selectedSessionId,
    setSelectedSessionId,
    selectedSession,
    recordedVideos,
    attendance,
    combinedAttendanceRows,
    reviewQueue,
    auditLogs,
    behaviourSummary,
    attendanceStats,
    liveCamStatus,
    liveStream,
    latestFrame,
    estimatedFps,
    liveCamError,
    startLiveCamera,
    pauseLiveCamera,
    resumeLiveCamera,
    stopLiveCamera,
    videoStatusMsg,
    clearVideoStatusMsg,
    uploadedVideoUrl,
    uploadedVideoName,
    clearUploadedVideo,
    annotatedFrameUrl,
    videoTimeline,
    replayIndex,
    setReplayIndex,
    replayPlaying,
    setReplayPlaying,
    videoProgress,
    clearAnnotatedPreview,
    teacherName,
    setTeacherName,
    authUser,
    signIn,
    registerTeacher,
    signOut,
    overrideTarget,
    openOverrideModal,
    closeOverrideModal,
    submitManualOverride,
    refreshAll,
    refreshRecordedVideos,
    startLecture,
    stopLecture,
    processVideoSource,
    uploadVideoFile,
    confirmTrack,
    createClassroom,
    createAndEnrollStudent,
    enrollExistingStudent,
    toggleStudentConsent,
    enrollStudentFacePhoto,
    assignStudentSeat,
  };

  return <ClassroomContext.Provider value={value}>{children}</ClassroomContext.Provider>;
};

export function useClassroomSession(): ClassroomContextValue {
  const ctx = useContext(ClassroomContext);
  if (!ctx) {
    throw new Error('useClassroomSession must be used inside a ClassroomProvider.');
  }
  return ctx;
}
