import React, { useMemo, useState } from 'react';
import { Play, Plus, Square } from 'lucide-react';
import { useClassroomSession } from '../context/ClassroomContext';
import { getBehaviourMeta } from '../constants/behaviours';
import {
  Badge,
  Button,
  Card,
  CardHeader,
  EmptyState,
  Modal,
  Select,
  Skeleton,
  StatTile,
} from '../components/ui';

export const OverviewPage: React.FC = () => {
  const {
    loading,
    isActionPending,
    classrooms,
    selectedClassroomId,
    sessions,
    selectedSession,
    selectedSessionId,
    setSelectedSessionId,
    attendanceStats,
    auditLogs,
    allStudents,
    behaviourSummary,
    liveCamStatus,
    latestFrame,
    startLecture,
    stopLecture,
    createClassroom,
    setActivePage,
  } = useClassroomSession();

  const [subjectTitle, setSubjectTitle] = useState('');
  const [durationMinutes, setDurationMinutes] = useState(60);

  const [classroomModalOpen, setClassroomModalOpen] = useState(false);
  const [newName, setNewName] = useState('');
  const [newRoom, setNewRoom] = useState('');
  const [newCam, setNewCam] = useState('0');
  const [newCap, setNewCap] = useState(70);

  const startingLecture = isActionPending('startLecture');
  const stoppingLecture = isActionPending('stopLecture');
  const creatingClassroom = isActionPending('createClassroom');

  const handleStart = async (e: React.FormEvent) => {
    e.preventDefault();
    const created = await startLecture(subjectTitle, durationMinutes);
    if (created) {
      setSubjectTitle('');
    }
  };

  const handleCreateClassroom = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newName.trim() || !newRoom.trim()) return;
    try {
      await createClassroom({
        name: newName.trim(),
        room_number: newRoom.trim(),
        camera_source: newCam.trim() || '0',
        total_capacity: Math.max(10, Number(newCap) || 70),
      });
      setNewName('');
      setNewRoom('');
      setClassroomModalOpen(false);
    } catch {
      // surfaced via top status bar
    }
  };

  const topActivities = useMemo(() => {
    if (!behaviourSummary || behaviourSummary.observable_observations === 0) return [];
    return [...behaviourSummary.distribution]
      .filter((d) => d.count > 0)
      .sort((a, b) => b.count - a.count)
      .slice(0, 4);
  }, [behaviourSummary]);

  const recentFeed = useMemo(() => {
    const items: Array<{ id: string; title: string; detail: string; time: string }> = [];

    for (const log of auditLogs.slice(0, 5)) {
      const stu = allStudents.find((s) => s.id === log.student_id);
      items.push({
        id: `audit-${log.id}`,
        title: stu ? `${stu.full_name} (${stu.roll_number})` : log.student_id,
        detail: `${log.previous_status} → ${log.new_status}`,
        time: new Date(log.created_at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      });
    }

    for (const sess of sessions.slice(0, 4)) {
      items.push({
        id: `sess-${sess.id}`,
        title: sess.subject_title,
        detail: `${sess.status} • ${sess.duration_minutes}m`,
        time: new Date(sess.start_time).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      });
    }

    return items.slice(0, 6);
  }, [allStudents, auditLogs, sessions]);

  if (loading) {
    return (
      <div className="space-y-5">
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
          {[1, 2, 3, 4].map((i) => (
            <Skeleton key={i} className="h-24 w-full" rounded="xl" />
          ))}
        </div>
        <Skeleton className="h-16 w-full" rounded="xl" />
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
          <Skeleton className="h-64 w-full" rounded="xl" />
          <Skeleton className="h-64 w-full" rounded="xl" />
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-5">
      {/* Clean inline empty state if no classroom exists */}
      {classrooms.length === 0 && (
        <Card padding="md">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <span className="text-[13px] font-medium text-[#111111]">No classrooms yet</span>
            <Button
              variant="primary"
              size="sm"
              icon={<Plus className="w-3.5 h-3.5" strokeWidth={1.5} />}
              onClick={() => setClassroomModalOpen(true)}
            >
              New Classroom
            </Button>
          </div>
        </Card>
      )}

      {/* Clean 4-Column Metric Bar */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <StatTile label="Enrolled" value={attendanceStats.totalCount} />
        <StatTile label="Present" value={attendanceStats.presentCount} />
        <StatTile label="Below 75%" value={attendanceStats.belowCount} />
        <StatTile label="Attendance" value={`${attendanceStats.classAvgPct}%`} />
      </div>

      {/* Single Horizontal Session Bar */}
      <Card padding="md">
        <form onSubmit={handleStart} className="grid grid-cols-1 md:grid-cols-12 gap-3 items-center">
          <div className="md:col-span-4">
            <Select
              aria-label="Session"
              value={selectedSessionId}
              onChange={(e) => setSelectedSessionId(e.target.value)}
              containerClassName="w-full"
            >
              {sessions.length === 0 && <option value="">No sessions</option>}
              {sessions.map((s) => (
                <option key={s.id} value={s.id}>
                  [{s.status}] {s.subject_title} ({s.duration_minutes}m)
                </option>
              ))}
            </Select>
          </div>

          <div className="md:col-span-4">
            <input
              type="text"
              value={subjectTitle}
              onChange={(e) => setSubjectTitle(e.target.value)}
              placeholder="Lecture title"
              className="w-full h-8 px-3 text-[13px] bg-white text-[#111111] placeholder:text-[#6E6E73] border border-[#E5E5E7] rounded-lg focus:outline-none focus:border-[#111111]"
            />
          </div>

          <div className="md:col-span-1">
            <input
              type="number"
              min={1}
              aria-label="Duration minutes"
              value={durationMinutes}
              onChange={(e) => setDurationMinutes(Number(e.target.value))}
              className="w-full h-8 px-2.5 text-[13px] tabular-nums bg-white text-[#111111] border border-[#E5E5E7] rounded-lg focus:outline-none focus:border-[#111111]"
            />
          </div>

          <div className="md:col-span-3 flex items-center gap-2">
            <Button
              type="submit"
              variant="primary"
              size="sm"
              className="flex-1"
              disabled={!selectedClassroomId || stoppingLecture}
              loading={startingLecture}
              icon={<Play className="w-3.5 h-3.5" strokeWidth={1.5} />}
            >
              Start Lecture
            </Button>
            <Button
              type="button"
              variant="secondary"
              size="sm"
              className="flex-1"
              disabled={!selectedSession || selectedSession.status !== 'ACTIVE' || startingLecture}
              loading={stoppingLecture}
              onClick={stopLecture}
              icon={<Square className="w-3.5 h-3.5" strokeWidth={1.5} />}
            >
              Stop Lecture
            </Button>
          </div>
        </form>
      </Card>

      {/* Bottom 2-Column Workspace */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5 items-start">
        <Card>
          <CardHeader
            title="Live Feed"
            action={
              <Button variant="ghost" size="xs" onClick={() => setActivePage('live')}>
                Open Camera
              </Button>
            }
          />
          {!selectedSession ? (
            <EmptyState compact title="No active session" />
          ) : (
            <div className="p-5 space-y-4">
              <div className="flex items-center justify-between gap-3">
                <span className="text-[13px] font-medium text-[#111111] truncate">
                  {selectedSession.subject_title}
                </span>
                <Badge
                  tone={
                    liveCamStatus === 'active' || selectedSession.status === 'ACTIVE'
                      ? 'success'
                      : 'neutral'
                  }
                  pulse={liveCamStatus === 'active'}
                >
                  {liveCamStatus === 'active' ? 'LIVE' : selectedSession.status}
                </Badge>
              </div>

              <div className="grid grid-cols-3 gap-3 text-[12px]">
                <div className="p-3 rounded-lg bg-[#F7F7F8] border border-[#E5E5E7]">
                  <div className="text-[#6E6E73]">Camera</div>
                  <div className="font-medium text-[#111111] capitalize mt-0.5">{liveCamStatus}</div>
                </div>
                <div className="p-3 rounded-lg bg-[#F7F7F8] border border-[#E5E5E7]">
                  <div className="text-[#6E6E73]">Detected</div>
                  <div className="font-medium text-[#111111] tabular-nums mt-0.5">
                    {latestFrame ? latestFrame.active_students : 0}
                  </div>
                </div>
                <div className="p-3 rounded-lg bg-[#F7F7F8] border border-[#E5E5E7]">
                  <div className="text-[#6E6E73]">Samples</div>
                  <div className="font-medium text-[#111111] tabular-nums mt-0.5">
                    {behaviourSummary?.total_observations ?? 0}
                  </div>
                </div>
              </div>

              {topActivities.length > 0 && (
                <div className="space-y-2 pt-1">
                  {topActivities.map((item) => {
                    const meta = getBehaviourMeta(item.behaviour);
                    return (
                      <div key={item.behaviour} className="space-y-1">
                        <div className="flex justify-between text-[12px]">
                          <span className="text-[#111111]">{meta.label}</span>
                          <span className="text-[#6E6E73] tabular-nums">{item.percentage}%</span>
                        </div>
                        <div className="h-1 bg-[#F7F7F8] rounded-full overflow-hidden">
                          <div
                            className="h-full rounded-full transition-[width] duration-300 ease-apple"
                            style={{
                              width: `${Math.min(100, item.percentage)}%`,
                              backgroundColor: meta.barColor,
                            }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          )}
        </Card>

        <Card>
          <CardHeader
            title="Recent Activity"
            action={
              <Button variant="ghost" size="xs" onClick={() => setActivePage('reports')}>
                View All
              </Button>
            }
          />
          {recentFeed.length === 0 ? (
            <EmptyState compact title="No activity yet" />
          ) : (
            <div className="divide-y divide-[#E5E5E7]">
              {recentFeed.map((item) => (
                <div key={item.id} className="px-5 py-3 flex items-center justify-between gap-3">
                  <div className="min-w-0">
                    <div className="text-[13px] font-medium text-[#111111] truncate">
                      {item.title}
                    </div>
                    <div className="text-[12px] text-[#6E6E73] truncate">{item.detail}</div>
                  </div>
                  <span className="text-[11px] text-[#6E6E73] tabular-nums shrink-0">
                    {item.time}
                  </span>
                </div>
              ))}
            </div>
          )}
        </Card>
      </div>

      {/* Inline Create Classroom Modal */}
      <Modal
        open={classroomModalOpen}
        onClose={() => setClassroomModalOpen(false)}
        title="New Classroom"
      >
        <form onSubmit={handleCreateClassroom} className="space-y-3.5 text-[13px]">
          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-[12px] font-medium text-[#111111] mb-1">Name</label>
              <input
                type="text"
                required
                value={newName}
                onChange={(e) => setNewName(e.target.value)}
                placeholder="CS-101"
                className="w-full h-9 px-3 bg-white border border-[#E5E5E7] rounded-lg focus:outline-none focus:border-[#111111]"
              />
            </div>
            <div>
              <label className="block text-[12px] font-medium text-[#111111] mb-1">Room</label>
              <input
                type="text"
                required
                value={newRoom}
                onChange={(e) => setNewRoom(e.target.value)}
                placeholder="402"
                className="w-full h-9 px-3 bg-white border border-[#E5E5E7] rounded-lg focus:outline-none focus:border-[#111111]"
              />
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-[12px] font-medium text-[#111111] mb-1">Camera</label>
              <input
                type="text"
                value={newCam}
                onChange={(e) => setNewCam(e.target.value)}
                placeholder="0"
                className="w-full h-9 px-3 bg-white border border-[#E5E5E7] rounded-lg focus:outline-none focus:border-[#111111]"
              />
            </div>
            <div>
              <label className="block text-[12px] font-medium text-[#111111] mb-1">Capacity</label>
              <input
                type="number"
                min={10}
                max={120}
                value={newCap}
                onChange={(e) => setNewCap(Number(e.target.value))}
                className="w-full h-9 px-3 tabular-nums bg-white border border-[#E5E5E7] rounded-lg focus:outline-none focus:border-[#111111]"
              />
            </div>
          </div>

          <div className="flex justify-end gap-2 pt-2">
            <Button variant="ghost" onClick={() => setClassroomModalOpen(false)}>
              Cancel
            </Button>
            <Button type="submit" variant="primary" loading={creatingClassroom}>
              Create
            </Button>
          </div>
        </form>
      </Modal>
    </div>
  );
};
