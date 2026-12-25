import React, { useEffect, useState } from 'react';
import { api, StudentTimeline } from '../api';
import {
  BEHAVIOUR_CLASSES,
  ETHICAL_NOTICE_TEXT,
  getBehaviourMeta,
} from '../constants/behaviours';
import { useClassroomSession } from '../context/ClassroomContext';
import {
  Badge,
  Card,
  CardHeader,
  EmptyState,
  Select,
  Skeleton,
} from '../components/ui';

export const ObservationsPage: React.FC = () => {
  const {
    loading,
    sessions,
    selectedSessionId,
    setSelectedSessionId,
    behaviourSummary,
    enrolledStudents,
  } = useClassroomSession();

  const [timelineStudentId, setTimelineStudentId] = useState('');
  const [studentTimeline, setStudentTimeline] = useState<StudentTimeline | null>(null);
  const [timelineLoading, setTimelineLoading] = useState(false);
  const [timelineError, setTimelineError] = useState<string | null>(null);

  useEffect(() => {
    if (!selectedSessionId || !timelineStudentId) {
      setStudentTimeline(null);
      setTimelineError(null);
      return;
    }
    const controller = new AbortController();
    setTimelineLoading(true);
    setTimelineError(null);
    api
      .getStudentTimeline(timelineStudentId, selectedSessionId, controller.signal)
      .then((res) => {
        if (!controller.signal.aborted) {
          setStudentTimeline(res);
        }
      })
      .catch((err) => {
        if (!controller.signal.aborted) {
          setTimelineError(err instanceof Error ? err.message : 'Failed to load timeline.');
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setTimelineLoading(false);
        }
      });
    return () => controller.abort();
  }, [selectedSessionId, timelineStudentId]);

  const distributionByClass = new Map(
    (behaviourSummary?.distribution || []).map((d) => [d.behaviour, d])
  );

  if (loading) {
    return (
      <div className="space-y-4">
        <Skeleton className="h-56 w-full" rounded="xl" />
        <Skeleton className="h-56 w-full" rounded="xl" />
      </div>
    );
  }

  return (
    <div className="space-y-5">
      <Card>
        <CardHeader
          title="Posture Observations"
          action={
            <div className="flex flex-wrap items-center gap-2.5">
              <Badge tone="neutral">Experimental</Badge>
              <div className="w-52">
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
          }
        />

        <div className="p-5">
          {!selectedSessionId ? (
            <EmptyState compact title="No session selected" />
          ) : (
            <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3.5">
              {BEHAVIOUR_CLASSES.map((meta) => {
                const stat = distributionByClass.get(meta.key);
                const pct = stat?.percentage ?? 0;
                const count = stat?.count ?? 0;
                const mins = stat?.duration_minutes ?? 0;

                return (
                  <div
                    key={meta.key}
                    className="p-3.5 rounded-xl bg-[#F7F7F8] border border-[#E5E5E7] space-y-2.5"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[13px] font-medium text-[#111111] truncate">
                        {meta.label}
                      </span>
                      <span className="text-[13px] font-semibold text-[#111111] tabular-nums shrink-0">
                        {pct}%
                      </span>
                    </div>

                    <div className="h-1.5 bg-[#E5E5E7] rounded-full overflow-hidden">
                      <div
                        className="h-full rounded-full transition-[width] duration-300 ease-apple"
                        style={{
                          width: `${Math.min(100, pct)}%`,
                          backgroundColor: meta.barColor,
                        }}
                      />
                    </div>

                    <div className="flex items-center justify-between text-[11px] text-[#6E6E73] tabular-nums">
                      <span>{count} samples</span>
                      <span>{mins}m</span>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </Card>

      <Card>
        <CardHeader
          title="Student Timeline"
          action={
            <div className="w-60">
              <Select
                aria-label="Select student"
                value={timelineStudentId}
                onChange={(e) => setTimelineStudentId(e.target.value)}
                disabled={!selectedSessionId}
                containerClassName="w-full"
              >
                <option value="">Select student</option>
                {enrolledStudents.map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.roll_number} — {s.full_name}
                  </option>
                ))}
              </Select>
            </div>
          }
        />

        <div className="p-5">
          {!selectedSessionId || !timelineStudentId ? (
            <EmptyState compact title="Select a student to inspect intervals" />
          ) : timelineLoading ? (
            <Skeleton className="h-28 w-full" rounded="lg" />
          ) : timelineError ? (
            <div className="p-3 rounded-lg bg-[#F7F7F8] border border-[#E5E5E7] text-[12px] text-[#DC2626]">
              {timelineError}
            </div>
          ) : !studentTimeline || studentTimeline.total_observations === 0 ? (
            <EmptyState compact title="No observations recorded" />
          ) : (
            <div className="space-y-4">
              <div className="grid grid-cols-2 lg:grid-cols-4 gap-2.5">
                {Object.entries(studentTimeline.breakdown_minutes).map(([key, mins]) => {
                  const label = key === 'unobservable' ? 'Unobservable' : getBehaviourMeta(key).label;
                  const pct = studentTimeline.breakdown_percentages?.[key] ?? 0;

                  return (
                    <div
                      key={key}
                      className="px-3 py-2 rounded-lg bg-[#F7F7F8] border border-[#E5E5E7] flex items-center justify-between gap-2 text-[12px]"
                    >
                      <span className="text-[#111111] truncate">{label}</span>
                      <span className="font-mono font-medium text-[#111111] tabular-nums shrink-0">
                        {mins}m ({pct}%)
                      </span>
                    </div>
                  );
                })}
              </div>

              {studentTimeline.timeline_buckets.length > 0 && (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
                  {studentTimeline.timeline_buckets.map((bucket, idx) => {
                    const label = String(
                      bucket.interval || bucket.bucket_label || `B${idx + 1}`
                    );
                    const activities = Object.entries(bucket)
                      .filter(
                        ([k, v]) =>
                          k !== 'interval' &&
                          k !== 'bucket_label' &&
                          typeof v === 'number' &&
                          v > 0
                      )
                      .sort(([, a], [, b]) => Number(b) - Number(a));

                    return (
                      <div
                        key={label}
                        className="p-3 rounded-lg bg-white border border-[#E5E5E7] flex items-start justify-between gap-3 text-[12px]"
                      >
                        <span className="font-mono font-semibold text-[#111111] tabular-nums shrink-0">
                          {label}
                        </span>
                        <div className="flex-1 flex flex-wrap justify-end gap-1.5">
                          {activities.length === 0 ? (
                            <span className="text-[#6E6E73]">None</span>
                          ) : (
                            activities.map(([k, sec]) => (
                              <span
                                key={k}
                                className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-[#F7F7F8] border border-[#E5E5E7] text-[#111111] text-[11px] tabular-nums"
                              >
                                <span>{getBehaviourMeta(k).shortLabel}</span>
                                <span className="text-[#6E6E73]">{String(sec)}s</span>
                              </span>
                            ))
                          )}
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          )}
        </div>
      </Card>

      {/* Single Concise 1-Line Ethical Note */}
      <p className="text-[12px] text-[#6E6E73] px-1">
        {ETHICAL_NOTICE_TEXT}
      </p>
    </div>
  );
};
