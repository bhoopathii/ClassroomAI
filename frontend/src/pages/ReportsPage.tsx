import React from 'react';
import {
  Download,
  FileSpreadsheet,
  Printer,
  RefreshCw,
} from 'lucide-react';
import { getExportCsvUrl, getRecordedVideoUrl } from '../api';
import { useClassroomSession } from '../context/ClassroomContext';
import {
  Badge,
  Button,
  Card,
  CardHeader,
  EmptyState,
  Select,
  Skeleton,
} from '../components/ui';

export const ReportsPage: React.FC = () => {
  const {
    loading,
    selectedClassroom,
    sessions,
    selectedSession,
    selectedSessionId,
    setSelectedSessionId,
    combinedAttendanceRows,
    attendanceStats,
    recordedVideos,
    auditLogs,
    allStudents,
    refreshRecordedVideos,
  } = useClassroomSession();

  if (loading) {
    return (
      <div className="space-y-5">
        <Skeleton className="h-16 w-full" rounded="xl" />
        <Skeleton className="h-64 w-full" rounded="xl" />
      </div>
    );
  }

  return (
    <div className="space-y-5">
      <Card padding="md" className="no-print">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2.5">
            <div className="w-60">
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
            {selectedSession && (
              <Badge tone={selectedSession.status === 'ACTIVE' ? 'success' : 'neutral'}>
                {selectedSession.status}
              </Badge>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2">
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
            <Button
              variant="primary"
              size="sm"
              disabled={!selectedSessionId}
              icon={<Printer className="w-3.5 h-3.5" strokeWidth={1.5} />}
              onClick={() => window.print()}
            >
              Print PDF
            </Button>
          </div>
        </div>
      </Card>

      <Card className="overflow-hidden">
        <CardHeader
          title="Attendance Summary"
          subtitle={
            selectedSession
              ? `${selectedClassroom?.name || 'Classroom'} • ${selectedSession.subject_title}`
              : undefined
          }
        />

        {!selectedSession ? (
          <EmptyState compact title="No session selected" />
        ) : (
          <div>
            <div className="grid grid-cols-2 sm:grid-cols-4 border-b border-[#E5E5E7] bg-[#F7F7F8] divide-y sm:divide-y-0 sm:divide-x divide-[#E5E5E7]">
              <div className="p-4">
                <div className="text-[11px] text-[#6E6E73]">Enrolled</div>
                <div className="text-[18px] font-semibold text-[#111111] tabular-nums mt-0.5">
                  {attendanceStats.totalCount}
                </div>
              </div>
              <div className="p-4">
                <div className="text-[11px] text-[#6E6E73]">Present (≥75%)</div>
                <div className="text-[18px] font-semibold text-[#111111] tabular-nums mt-0.5">
                  {attendanceStats.presentCount}
                </div>
              </div>
              <div className="p-4">
                <div className="text-[11px] text-[#6E6E73]">Below 75%</div>
                <div className="text-[18px] font-semibold text-[#111111] tabular-nums mt-0.5">
                  {attendanceStats.belowCount}
                </div>
              </div>
              <div className="p-4">
                <div className="text-[11px] text-[#6E6E73]">Compliance</div>
                <div className="text-[18px] font-semibold text-[#111111] tabular-nums mt-0.5">
                  {attendanceStats.totalCount > 0
                    ? `${Math.round(
                        (attendanceStats.presentCount / attendanceStats.totalCount) * 100
                      )}%`
                    : '0%'}
                </div>
              </div>
            </div>

            {combinedAttendanceRows.length === 0 ? (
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
                      <th className="py-3 px-5">Window</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#E5E5E7]">
                    {combinedAttendanceRows.map((row) => (
                      <tr key={row.student_id}>
                        <td className="py-3 px-5 font-mono text-[12px] tabular-nums">
                          {row.roll_number}
                        </td>
                        <td className="py-3 px-4 font-medium text-[#111111]">
                          {row.student_name}
                          {row.manual_override && (
                            <span className="ml-2 text-[11px] text-[#6E6E73]">
                              (Overridden)
                            </span>
                          )}
                        </td>
                        <td className="py-3 px-4 tabular-nums">
                          {row.verified_presence_minutes}m / {row.total_lecture_minutes}m
                        </td>
                        <td className="py-3 px-4 font-mono tabular-nums">
                          {row.presence_percentage}%
                        </td>
                        <td className="py-3 px-4">
                          {row.status === 'PRESENT' ? (
                            <Badge tone="success">Present</Badge>
                          ) : row.status === 'BELOW_REQUIRED_ATTENDANCE' ? (
                            <Badge tone="error">Below 75%</Badge>
                          ) : (
                            <Badge tone="neutral">Review</Badge>
                          )}
                        </td>
                        <td className="py-3 px-5 font-mono text-[12px] text-[#6E6E73] tabular-nums">
                          {row.arrival_time || '--'} – {row.departure_time || '--'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}
      </Card>

      <Card className="no-print">
        <CardHeader
          title={`Recorded Videos (${recordedVideos.length})`}
          action={
            <Button
              variant="secondary"
              size="xs"
              icon={<RefreshCw className="w-3.5 h-3.5" strokeWidth={1.5} />}
              onClick={refreshRecordedVideos}
            >
              Refresh
            </Button>
          }
        />
        <div className="p-5">
          {recordedVideos.length === 0 ? (
            <EmptyState compact title="No recorded videos" />
          ) : (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {recordedVideos.map((vid) => (
                <div
                  key={vid.session_id}
                  className="p-4 rounded-xl bg-[#F7F7F8] border border-[#E5E5E7] space-y-3"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <div className="text-[13px] font-semibold text-[#111111] truncate">
                        {vid.subject_title}
                      </div>
                      <div className="text-[12px] text-[#6E6E73] tabular-nums mt-0.5">
                        {vid.classroom_name} • {vid.file_size_mb} MB
                      </div>
                    </div>
                    <a
                      href={getRecordedVideoUrl(vid.video_url, true)}
                      className="inline-flex items-center gap-1.5 h-7 px-2.5 rounded-lg bg-[#111111] hover:bg-[#2B2B2B] text-white text-[12px] font-medium whitespace-nowrap transition-colors"
                    >
                      <Download className="w-3.5 h-3.5" strokeWidth={1.5} />
                      <span>Download MP4</span>
                    </a>
                  </div>
                  <video
                    controls
                    preload="metadata"
                    src={getRecordedVideoUrl(vid.video_url)}
                    className="w-full rounded-lg border border-[#E5E5E7] bg-[#111111] max-h-60"
                  />
                </div>
              ))}
            </div>
          )}
        </div>
      </Card>

      <Card className="overflow-hidden">
        <CardHeader title={`Audit Log (${auditLogs.length})`} />

        {!selectedSessionId || auditLogs.length === 0 ? (
          <EmptyState compact title="No manual overrides" />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-[13px]">
              <thead>
                <tr className="bg-[#F7F7F8] border-b border-[#E5E5E7] text-[11px] font-medium uppercase tracking-wider text-[#6E6E73]">
                  <th className="py-3 px-5">Student</th>
                  <th className="py-3 px-4">Change</th>
                  <th className="py-3 px-4">Reason</th>
                  <th className="py-3 px-4">By</th>
                  <th className="py-3 px-5 text-right">Time</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#E5E5E7]">
                {auditLogs.map((log) => {
                  const stu = allStudents.find((s) => s.id === log.student_id);
                  return (
                    <tr key={log.id} className="hover:bg-[#F7F7F8] transition-colors">
                      <td className="py-3 px-5 font-medium text-[#111111] whitespace-nowrap">
                        {stu ? `${stu.full_name} (${stu.roll_number})` : log.student_id}
                      </td>
                      <td className="py-3 px-4 font-mono text-[12px] whitespace-nowrap">
                        <span className="text-[#6E6E73]">{log.previous_status}</span>
                        <span className="mx-1.5 text-[#6E6E73]">→</span>
                        <span className="font-semibold text-[#111111]">{log.new_status}</span>
                      </td>
                      <td className="py-3 px-4 text-[#111111] max-w-md">{log.reason}</td>
                      <td className="py-3 px-4 text-[#6E6E73] whitespace-nowrap">
                        {log.modified_by}
                      </td>
                      <td className="py-3 px-5 text-right font-mono text-[12px] text-[#6E6E73] tabular-nums whitespace-nowrap">
                        {new Date(log.created_at).toLocaleString()}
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
