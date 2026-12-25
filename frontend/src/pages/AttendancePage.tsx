import React, { useMemo, useState } from 'react';
import { FileSpreadsheet } from 'lucide-react';
import { getExportCsvUrl } from '../api';
import { useClassroomSession } from '../context/ClassroomContext';
import { ATTENDANCE_THRESHOLD_PERCENT } from '../constants/behaviours';
import {
  Badge,
  Button,
  Card,
  CardHeader,
  EmptyState,
  SearchInput,
  Select,
  Skeleton,
} from '../components/ui';

type StatusFilter = 'ALL' | 'PRESENT' | 'NEEDS_MANUAL_REVIEW' | 'BELOW_REQUIRED_ATTENDANCE';

export const AttendancePage: React.FC = () => {
  const {
    loading,
    sessions,
    selectedSession,
    selectedSessionId,
    setSelectedSessionId,
    combinedAttendanceRows,
    attendanceStats,
    reviewQueue,
    openOverrideModal,
    setActivePage,
  } = useClassroomSession();

  const [searchQuery, setSearchQuery] = useState('');
  const [statusFilter, setStatusFilter] = useState<StatusFilter>('ALL');

  const filteredRows = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return combinedAttendanceRows.filter((row) => {
      if (statusFilter === 'PRESENT' && row.status !== 'PRESENT') return false;
      if (
        statusFilter === 'NEEDS_MANUAL_REVIEW' &&
        row.status !== 'NEEDS_MANUAL_REVIEW' &&
        !row.manual_review_required
      ) {
        return false;
      }
      if (
        statusFilter === 'BELOW_REQUIRED_ATTENDANCE' &&
        row.status !== 'BELOW_REQUIRED_ATTENDANCE'
      ) {
        return false;
      }
      if (q) {
        return (
          row.roll_number.toLowerCase().includes(q) ||
          row.student_name.toLowerCase().includes(q)
        );
      }
      return true;
    });
  }, [combinedAttendanceRows, searchQuery, statusFilter]);

  if (loading) {
    return (
      <div className="space-y-4">
        <Skeleton className="h-14 w-full" rounded="xl" />
        <Skeleton className="h-80 w-full" rounded="xl" />
      </div>
    );
  }

  return (
    <div className="space-y-5">
      <Card padding="md">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2.5">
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
            <Badge tone="neutral">75% Verified Presence</Badge>
            {selectedSession?.status === 'ACTIVE' && (
              <Badge tone="success" pulse>
                LIVE
              </Badge>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <SearchInput
              value={searchQuery}
              onChange={setSearchQuery}
              placeholder="Search roll or name"
              containerClassName="w-48"
            />
            <Select
              aria-label="Status"
              value={statusFilter}
              onChange={(e) => setStatusFilter(e.target.value as StatusFilter)}
              containerClassName="w-40"
            >
              <option value="ALL">All ({combinedAttendanceRows.length})</option>
              <option value="PRESENT">Present ({attendanceStats.presentCount})</option>
              <option value="NEEDS_MANUAL_REVIEW">
                Review ({attendanceStats.reviewCount})
              </option>
              <option value="BELOW_REQUIRED_ATTENDANCE">
                Below 75% ({attendanceStats.belowCount})
              </option>
            </Select>
            <Button
              variant="secondary"
              size="sm"
              disabled={!selectedSessionId}
              icon={<FileSpreadsheet className="w-3.5 h-3.5" strokeWidth={1.5} />}
              onClick={() => {
                if (selectedSessionId) {
                  window.open(getExportCsvUrl(selectedSessionId), '_blank');
                }
              }}
            >
              Export CSV
            </Button>
          </div>
        </div>
      </Card>

      {selectedSession?.status === 'ACTIVE' && (reviewQueue?.uncertain_tracks?.length || 0) > 0 && (
        <div className="px-4 py-2.5 rounded-xl bg-[#F7F7F8] border border-[#E5E5E7] flex flex-wrap items-center justify-between gap-3 text-[12px]">
          <span className="text-[#111111]">
            {reviewQueue?.uncertain_tracks.length} unverified track(s) active
          </span>
          <Button variant="secondary" size="xs" onClick={() => setActivePage('live')}>
            Confirm in Live Monitoring
          </Button>
        </div>
      )}

      <Card className="overflow-hidden">
        <CardHeader
          title="Attendance Records"
          subtitle="Verified presence duration (≥ 75% = Present)"
          action={
            <span className="text-[12px] text-[#6E6E73] tabular-nums">
              {filteredRows.length}
            </span>
          }
        />

        {!selectedSessionId ? (
          <EmptyState compact title="No active session" />
        ) : filteredRows.length === 0 ? (
          <EmptyState compact title="No attendance records" />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-[13px]">
              <thead>
                <tr className="bg-[#F7F7F8] border-b border-[#E5E5E7] text-[11px] font-medium uppercase tracking-wider text-[#6E6E73]">
                  <th className="py-3 px-5">Roll No</th>
                  <th className="py-3 px-4">Name</th>
                  <th className="py-3 px-4">Verified</th>
                  <th className="py-3 px-4">Presence %</th>
                  <th className="py-3 px-4">Status</th>
                  <th className="py-3 px-4">Window</th>
                  <th className="py-3 px-5 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#E5E5E7]">
                {filteredRows.map((student) => {
                  const pct = Math.max(0, Math.min(100, student.presence_percentage));

                  return (
                    <tr
                      key={student.student_id}
                      className="hover:bg-[#F7F7F8] ui-row"
                    >
                      <td className="py-3 px-5 font-mono text-[12px] text-[#111111] tabular-nums whitespace-nowrap">
                        {student.roll_number}
                      </td>
                      <td className="py-3 px-4">
                        <div className="flex items-center gap-2">
                          <span className="font-medium text-[#111111]">
                            {student.student_name}
                          </span>
                          {student.manual_override && (
                            <span className="text-[11px] px-1.5 py-0.5 rounded bg-[#F7F7F8] text-[#111111] border border-[#E5E5E7]">
                              Overridden
                            </span>
                          )}
                        </div>
                      </td>
                      <td className="py-3 px-4 tabular-nums whitespace-nowrap">
                        <span className="font-semibold text-[#111111]">
                          {student.verified_presence_minutes}m
                        </span>
                        <span className="text-[#6E6E73]"> / {student.total_lecture_minutes}m</span>
                      </td>
                      <td className="py-3 px-4 w-48">
                        <div className="flex items-center gap-2.5">
                          <div className="relative flex-1 h-1.5 bg-[#F7F7F8] border border-[#E5E5E7] rounded-full overflow-hidden">
                            <div
                              className="h-full bg-[#111111] rounded-full transition-[width] duration-300 ease-apple"
                              style={{ width: `${pct}%` }}
                            />
                            <div
                              className="absolute top-0 bottom-0 w-[1px] bg-[#6E6E73]"
                              style={{ left: `${ATTENDANCE_THRESHOLD_PERCENT}%` }}
                            />
                          </div>
                          <span className="font-mono text-[12px] text-[#111111] tabular-nums w-11 text-right">
                            {student.presence_percentage}%
                          </span>
                        </div>
                      </td>
                      <td className="py-3 px-4 whitespace-nowrap">
                        {student.status === 'PRESENT' && <Badge tone="success">Present</Badge>}
                        {student.status === 'NEEDS_MANUAL_REVIEW' && (
                          <Badge tone="neutral">Review</Badge>
                        )}
                        {student.status === 'BELOW_REQUIRED_ATTENDANCE' && (
                          <Badge tone="error">Below 75%</Badge>
                        )}
                      </td>
                      <td className="py-3 px-4 font-mono text-[12px] text-[#6E6E73] tabular-nums whitespace-nowrap">
                        {student.arrival_time || '--'} – {student.departure_time || '--'}
                      </td>
                      <td className="py-3 px-5 text-right whitespace-nowrap">
                        <Button
                          variant="ghost"
                          size="xs"
                          onClick={() =>
                            openOverrideModal({
                              student_id: student.student_id,
                              student_name: student.student_name,
                              roll_number: student.roll_number,
                              status: student.status,
                              verified_presence_minutes: student.verified_presence_minutes,
                              presence_percentage: student.presence_percentage,
                              arrival_time: student.arrival_time,
                              departure_time: student.departure_time,
                            })
                          }
                        >
                          Review
                        </Button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </div>
  );
};
