export interface Classroom {
  id: string;
  name: string;
  room_number: string;
  camera_source: string;
  total_capacity: number;
}

export interface Student {
  id: string;
  roll_number: string;
  full_name: string;
  email?: string | null;
  consent_given: boolean;
  alternative_attendance_mode: string;
  face_enrolled?: boolean;
  created_at: string;
}

export interface EnrolledStudent {
  id: string;
  roll_number: string;
  full_name: string;
  consent_given: boolean;
}

export interface SeatingAssignmentItem {
  id: string;
  classroom_id: string;
  student_id: string;
  row_number: number;
  bench_number: number;
  position: 'left' | 'center' | 'right' | string;
}

export interface LectureSession {
  id: string;
  classroom_id: string;
  subject_title: string;
  duration_minutes: number;
  status: 'ACTIVE' | 'COMPLETED' | string;
  start_time: string;
}

export interface AttendanceRecordItem {
  id: string;
  session_id: string;
  student_id: string;
  roll_number: string;
  student_name: string;
  total_lecture_minutes: number;
  verified_presence_minutes: number;
  uncertain_minutes: number;
  presence_percentage: number;
  status: 'PRESENT' | 'BELOW_REQUIRED_ATTENDANCE' | 'NEEDS_MANUAL_REVIEW' | string;
  arrival_time: string | null;
  departure_time: string | null;
  manual_review_required: boolean;
  manual_override: boolean;
  audit_notes: string | null;
}

export interface UncertainTrack {
  track_id: number;
  unknown_label?: string;
  first_seen: number;
  last_seen: number;
  observations: number;
  reason: string;
}

export interface ManualReviewQueue {
  session_id: string;
  manual_review_records: Array<{
    id: string;
    student_id: string;
    roll_number: string;
    student_name: string;
    verified_presence_minutes: number;
    uncertain_minutes: number;
    presence_percentage: number;
    status: string;
    audit_notes: string | null;
  }>;
  uncertain_tracks: UncertainTrack[];
}

export interface AuditLogEntry {
  id: string;
  session_id: string;
  student_id: string;
  previous_status: string;
  new_status: string;
  modified_by: string;
  reason: string;
  created_at: string;
}

export interface SessionBehaviourSummary {
  session_id: string;
  total_observations: number;
  observable_observations: number;
  unobservable_observations: number;
  model_validation_status: string;
  distribution: Array<{
    behaviour: string;
    count: number;
    duration_minutes: number;
    percentage: number;
  }>;
  disclaimer: string;
}

export interface StudentTimelineBucket {
  interval?: string;
  bucket_label?: string;
  primary_activity?: string;
  duration_minutes?: number;
  [key: string]: unknown;
}

export interface StudentTimeline {
  student_id: string;
  roll_number: string;
  student_name: string;
  breakdown_minutes: Record<string, number>;
  breakdown_percentages: Record<string, number>;
  timeline_buckets: StudentTimelineBucket[];
  total_observations: number;
  observable_observations: number;
  unobservable_observations: number;
  model_validation_status: string;
  disclaimer: string;
}

export interface RecordedVideoItem {
  session_id: string;
  classroom_id: string | null;
  classroom_name: string;
  subject_title: string;
  status: string;
  start_time: string | null;
  file_size_mb: number;
  video_url: string;
}

export interface FrameObservation {
  track_id: number;
  student_id: string | null;
  student_name?: string | null;
  box: [number, number, number, number];
  behaviour: string;
  confidence: number;
  is_observable?: boolean;
  identity_confidence?: number;
  tsm_prediction?: string | null;
  xgboost_prediction?: string | null;
  is_verified: boolean;
  match_status: string;
}

export interface ProcessFrameResponse {
  frame_idx: number;
  timestamp: number;
  latency_ms: number;
  frame_width?: number;
  frame_height?: number;
  active_students: number;
  observations: FrameObservation[];
}

export interface LatestFrameState {
  session_id: string;
  is_processing_video: boolean;
  frames_processed: number;
  total_frames: number | null;
  video_fps: number;
  has_image: boolean;
  available_frames: number[];
  latest_frame: ProcessFrameResponse | null;
  video_error: string | null;
}

export interface VideoFramesTimeline {
  session_id: string;
  video_fps: number;
  frames: ProcessFrameResponse[];
}

export interface AuthTokenResponse {
  access_token: string;
  token_type: string;
  user_id: string;
  email: string;
  full_name: string;
  role: string;
}

export interface HealthResponse {
  status: string;
  database: string;
}

export interface DashboardSummary {
  total_students: number;
  active_sessions: number;
  system_status: string;
  attendance_rule: string;
  ethical_framework: string;
  supported_behaviour_classes: number;
}

export const API_BASE = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/+$/, '');

let authToken: string | null = null;

export function setAuthToken(token: string | null) {
  authToken = token;
}

export function getExportCsvUrl(sessionId: string): string {
  return `${API_BASE}/api/attendance/export/csv/${encodeURIComponent(sessionId)}`;
}

export function getRecordedVideoUrl(videoUrl: string, download = false): string {
  const base = `${API_BASE}${videoUrl}`;
  return download ? `${base}?download=true` : base;
}

export function getAnnotatedFrameUrl(sessionId: string, frameIdx?: number): string {
  const base = `${API_BASE}/api/classrooms/sessions/${encodeURIComponent(sessionId)}/latest-frame.jpg`;
  return frameIdx !== undefined ? `${base}?frame_idx=${frameIdx}` : base;
}

async function parseErrorDetail(res: Response, fallback: string): Promise<string> {
  try {
    const raw = await res.text();
    if (raw) {
      const data = JSON.parse(raw);
      if (data?.detail) {
        return typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail);
      }
    }
  } catch {
    // ignore non-json error body
  }

  if (res.status >= 500) {
    return 'Backend error or unavailable — ensure the FastAPI server is running.';
  }
  return `${fallback} (${res.status})`;
}

async function safeFetch(url: string, options?: RequestInit): Promise<Response> {
  const fullUrl = url.startsWith('http') ? url : `${API_BASE}${url}`;
  try {
    return await fetch(fullUrl, options);
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw err;
    }
    throw new Error('Backend unavailable — ensure FastAPI is running on the configured port (8001 locally).');
  }
}

async function request<T>(url: string, options?: RequestInit): Promise<T> {
  const authHeaders: Record<string, string> = authToken ? { Authorization: `Bearer ${authToken}` } : {};
  const res = await safeFetch(url, {
    ...options,
    headers: {
      'Content-Type': 'application/json',
      ...authHeaders,
      ...(options?.headers || {}),
    },
  });

  if (!res.ok) {
    throw new Error(await parseErrorDetail(res, 'Request failed'));
  }
  return res.json() as Promise<T>;
}

export const api = {
  getHealth: () => request<HealthResponse>('/health'),
  getDashboardSummary: () => request<DashboardSummary>('/api/analytics/dashboard/summary'),

  login: (payload: { email: string; password: string }) =>
    request<AuthTokenResponse>('/api/auth/login', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  register: (payload: { email: string; password: string; full_name: string; role?: string }) =>
    request<AuthTokenResponse>('/api/auth/register', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  listClassrooms: () => request<Classroom[]>('/api/classrooms'),
  createClassroom: (payload: { name: string; room_number: string; camera_source?: string; total_capacity?: number }) =>
    request<{ id: string; name: string; room_number: string }>('/api/classrooms', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  listClassroomStudents: (classroomId: string) =>
    request<EnrolledStudent[]>(`/api/classrooms/${classroomId}/students`),
  enrollStudentInClassroom: (classroomId: string, studentId: string) =>
    request<{ message: string; enrollment_id: string }>(`/api/classrooms/${classroomId}/enroll`, {
      method: 'POST',
      body: JSON.stringify({ student_id: studentId }),
    }),

  listStudents: () => request<Student[]>('/api/students'),
  createStudent: (payload: {
    roll_number: string;
    full_name: string;
    email?: string;
    consent_given: boolean;
    alternative_attendance_mode?: string;
  }) =>
    request<Student>('/api/students', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  updateConsent: (studentId: string, consentGiven: boolean, alternativeMode = 'MANUAL_REVIEW') =>
    request<{ message: string; consent_given: boolean; purged_embeddings?: number }>(
      `/api/students/${studentId}/consent`,
      {
        method: 'PUT',
        body: JSON.stringify({ consent_given: consentGiven, alternative_mode: alternativeMode }),
      }
    ),
  listSeating: (classroomId?: string) =>
    request<SeatingAssignmentItem[]>(
      classroomId
        ? `/api/students/seating?classroom_id=${encodeURIComponent(classroomId)}`
        : '/api/students/seating'
    ),
  assignSeating: (payload: {
    classroom_id?: string;
    student_id: string;
    row_number: number;
    bench_number: number;
    position?: 'left' | 'center' | 'right' | string;
  }) =>
    request<{ message: string }>('/api/students/seating', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  enrollStudentFace: async (studentId: string, file: File) => {
    const formData = new FormData();
    formData.append('file', file);
    const headers: Record<string, string> = authToken ? { Authorization: `Bearer ${authToken}` } : {};
    const res = await safeFetch(`/api/students/${encodeURIComponent(studentId)}/face-enroll`, {
      method: 'POST',
      headers,
      body: formData,
    });
    if (!res.ok) {
      throw new Error(await parseErrorDetail(res, 'Face enrollment failed'));
    }
    return res.json() as Promise<{ message: string; student_id: string; embedding_dim: number; total_embeddings: number }>;
  },

  listSessions: (classroomId?: string, signal?: AbortSignal) =>
    request<LectureSession[]>(
      classroomId ? `/api/classrooms/sessions?classroom_id=${encodeURIComponent(classroomId)}` : '/api/classrooms/sessions',
      { signal }
    ),
  listRecordedVideos: () => request<RecordedVideoItem[]>('/api/classrooms/recorded-videos'),
  startSession: (payload: { classroom_id: string; subject_title: string; duration_minutes: number }) =>
    request<LectureSession>('/api/classrooms/sessions/start', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  stopSession: (sessionId: string) =>
    request<{ message: string; session_id: string; status: string; persisted_records: number }>(
      `/api/classrooms/sessions/${sessionId}/stop`,
      { method: 'POST' }
    ),
  processSessionVideo: (sessionId: string, source?: string, maxFrames = 60) => {
    const params = new URLSearchParams();
    if (source) params.set('source', source);
    params.set('max_frames', String(maxFrames));
    return request<{ session_id: string; frames_processed: number; latest_frame?: ProcessFrameResponse | null }>(
      `/api/classrooms/sessions/${sessionId}/process-video?${params.toString()}`,
      { method: 'POST' }
    );
  },
  uploadSessionVideo: async (sessionId: string, file: File, maxFrames = 60) => {
    const formData = new FormData();
    formData.append('file', file);
    const headers: Record<string, string> = authToken ? { Authorization: `Bearer ${authToken}` } : {};
    const res = await safeFetch(
      `/api/classrooms/sessions/${encodeURIComponent(sessionId)}/upload-video?max_frames=${maxFrames}`,
      { method: 'POST', headers, body: formData }
    );
    if (!res.ok) {
      throw new Error(await parseErrorDetail(res, 'Video upload failed'));
    }
    return res.json() as Promise<{ session_id: string; frames_processed: number; latest_frame?: ProcessFrameResponse | null }>;
  },
  getLatestFrameState: (sessionId: string, signal?: AbortSignal) =>
    request<LatestFrameState>(`/api/classrooms/sessions/${encodeURIComponent(sessionId)}/latest-frame`, { signal }),
  getVideoFramesTimeline: (sessionId: string, signal?: AbortSignal) =>
    request<VideoFramesTimeline>(`/api/classrooms/sessions/${encodeURIComponent(sessionId)}/video-frames`, { signal }),
  processSessionFrame: async (sessionId: string, frameBlob: Blob, timestamp?: number, signal?: AbortSignal) => {
    const formData = new FormData();
    formData.append('file', frameBlob, 'frame.jpg');
    const tsParam = timestamp !== undefined ? `?timestamp=${timestamp}` : '';
    const headers: Record<string, string> = authToken ? { Authorization: `Bearer ${authToken}` } : {};
    const res = await safeFetch(
      `/api/classrooms/sessions/${encodeURIComponent(sessionId)}/process-frame${tsParam}`,
      { method: 'POST', headers, body: formData, signal }
    );
    if (!res.ok) {
      throw new Error(await parseErrorDetail(res, 'Frame processing failed'));
    }
    return res.json() as Promise<ProcessFrameResponse>;
  },

  getSessionAttendance: (sessionId: string, signal?: AbortSignal) =>
    request<AttendanceRecordItem[]>(`/api/attendance/session/${sessionId}`, { signal }),
  getManualReviewQueue: (sessionId: string, signal?: AbortSignal) =>
    request<ManualReviewQueue>(`/api/attendance/session/${sessionId}/review`, { signal }),
  confirmTrackIdentity: (sessionId: string, trackId: number, studentId: string) =>
    request<{ message: string; track_id: number; student_id: string }>(
      `/api/attendance/session/${sessionId}/confirm-track?track_id=${trackId}&student_id=${encodeURIComponent(studentId)}`,
      { method: 'POST' }
    ),
  overrideAttendance: (
    sessionId: string,
    payload: { student_id: string; new_status: 'PRESENT' | 'BELOW_REQUIRED_ATTENDANCE'; reason: string },
    teacherName = 'Teacher'
  ) =>
    request<{ message: string; previous_status: string; new_status: string; audit_logged: boolean }>(
      `/api/attendance/override?session_id=${encodeURIComponent(sessionId)}&teacher_name=${encodeURIComponent(teacherName)}`,
      {
        method: 'POST',
        body: JSON.stringify(payload),
      }
    ),
  getSessionAuditLog: (sessionId: string, signal?: AbortSignal) =>
    request<AuditLogEntry[]>(`/api/attendance/session/${sessionId}/audit`, { signal }),

  getSessionBehaviour: (sessionId: string, signal?: AbortSignal) =>
    request<SessionBehaviourSummary>(`/api/analytics/session/${sessionId}/behaviour`, { signal }),
  getStudentTimeline: (studentId: string, sessionId: string, signal?: AbortSignal) =>
    request<StudentTimeline>(
      `/api/analytics/student/${encodeURIComponent(studentId)}/timeline?session_id=${encodeURIComponent(sessionId)}`,
      { signal }
    ),
};
