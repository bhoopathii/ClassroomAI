import React, { useEffect, useMemo, useState } from 'react';
import { Plus, UserPlus, X } from 'lucide-react';
import { EnrolledStudent } from '../api';
import {
  loadStoredSeatingMap,
  SeatAssignmentMap,
  useClassroomSession,
} from '../context/ClassroomContext';
import {
  Badge,
  Button,
  Card,
  CardHeader,
  cn,
  EmptyState,
  Modal,
  Select,
  Skeleton,
} from '../components/ui';

interface SeatSlot {
  key: string;
  row_number: number;
  bench_number: number;
  position: 'left' | 'center' | 'right';
}

type SeatPresenceState = 'verified' | 'pending' | 'absent' | 'empty';

const POSITIONS: Array<'left' | 'center' | 'right'> = ['left', 'center', 'right'];

export const SeatingPage: React.FC = () => {
  const {
    loading,
    isActionPending,
    selectedClassroom,
    selectedClassroomId,
    enrolledStudents,
    seatingVersion,
    allStudents,
    selectedSession,
    combinedAttendanceRows,
    latestFrame,
    createClassroom,
    enrollExistingStudent,
    assignStudentSeat,
    openOverrideModal,
  } = useClassroomSession();

  const [seatMap, setSeatMap] = useState<SeatAssignmentMap>({});
  const [selectedSeat, setSelectedSeat] = useState<SeatSlot | null>(null);
  const [assignStudentId, setAssignStudentId] = useState('');

  const [classroomModalOpen, setClassroomModalOpen] = useState(false);
  const [enrollModalOpen, setEnrollModalOpen] = useState(false);
  const [newClassroomName, setNewClassroomName] = useState('');
  const [newRoomNumber, setNewRoomNumber] = useState('');
  const [newCameraSource, setNewCameraSource] = useState('0');
  const [newCapacity, setNewCapacity] = useState(70);
  const [modalError, setModalError] = useState<string | null>(null);

  const creatingClassroom = isActionPending('createClassroom');

  useEffect(() => {
    setSeatMap(loadStoredSeatingMap(selectedClassroomId));
    setSelectedSeat(null);
  }, [selectedClassroomId]);

  useEffect(() => {
    setSeatMap(loadStoredSeatingMap(selectedClassroomId));
  }, [selectedClassroomId, seatingVersion]);

  const totalSeatsTarget = Math.max(63, Math.min(72, selectedClassroom?.total_capacity || 70));
  const rowCount = Math.ceil(totalSeatsTarget / 9);
  const benchesPerRow = 3;

  const seatSlots = useMemo<SeatSlot[]>(() => {
    const slots: SeatSlot[] = [];
    for (let r = 1; r <= rowCount; r++) {
      for (let b = 1; b <= benchesPerRow; b++) {
        for (const pos of POSITIONS) {
          slots.push({
            key: `${r}-${b}-${pos}`,
            row_number: r,
            bench_number: b,
            position: pos,
          });
        }
      }
    }
    return slots;
  }, [rowCount]);

  const seatAssignments = useMemo(() => {
    const bySeatKey = new Map<string, EnrolledStudent>();
    const unplaced: EnrolledStudent[] = [];

    for (const student of enrolledStudents) {
      const saved = seatMap[student.id];
      if (saved) {
        const key = `${saved.row_number}-${saved.bench_number}-${saved.position}`;
        if (!bySeatKey.has(key) && seatSlots.some((s) => s.key === key)) {
          bySeatKey.set(key, student);
          continue;
        }
      }
      unplaced.push(student);
    }

    let slotIdx = 0;
    for (const student of unplaced) {
      while (slotIdx < seatSlots.length && bySeatKey.has(seatSlots[slotIdx].key)) {
        slotIdx += 1;
      }
      if (slotIdx < seatSlots.length) {
        bySeatKey.set(seatSlots[slotIdx].key, student);
        slotIdx += 1;
      }
    }

    return bySeatKey;
  }, [enrolledStudents, seatMap, seatSlots]);

  const attendanceByStudent = useMemo(
    () => new Map(combinedAttendanceRows.map((a) => [a.student_id, a])),
    [combinedAttendanceRows]
  );

  const liveObsByStudent = useMemo(() => {
    const map = new Map<string, boolean>();
    for (const obs of latestFrame?.observations || []) {
      if (obs.student_id) {
        map.set(obs.student_id, obs.is_verified);
      }
    }
    return map;
  }, [latestFrame]);

  const getSeatState = (student: EnrolledStudent | undefined): SeatPresenceState => {
    if (!student) return 'empty';
    const liveVerified = liveObsByStudent.get(student.id);
    const att = attendanceByStudent.get(student.id);

    if (att?.status === 'PRESENT' || liveVerified) return 'verified';
    if (selectedSession && att && att.verified_presence_minutes === 0 && !att.manual_review_required) {
      return 'absent';
    }
    if (selectedSession && att?.status === 'BELOW_REQUIRED_ATTENDANCE' && selectedSession.status === 'COMPLETED') {
      return 'absent';
    }
    return 'pending';
  };

  const selectedStudent = selectedSeat ? seatAssignments.get(selectedSeat.key) : undefined;
  const selectedAtt = selectedStudent ? attendanceByStudent.get(selectedStudent.id) : undefined;

  const unenrolledStudents = useMemo(() => {
    const enrolledIds = new Set(enrolledStudents.map((e) => e.id));
    return allStudents.filter((s) => !enrolledIds.has(s.id));
  }, [allStudents, enrolledStudents]);

  const handleAssignSeat = async () => {
    if (!selectedSeat || !assignStudentId || !selectedClassroomId) return;
    try {
      await assignStudentSeat(
        selectedClassroomId,
        assignStudentId,
        selectedSeat.row_number,
        selectedSeat.bench_number,
        selectedSeat.position
      );
      setSeatMap(loadStoredSeatingMap(selectedClassroomId));
      setAssignStudentId('');
    } catch {
      // handled globally
    }
  };

  const handleCreateClassroom = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newClassroomName.trim() || !newRoomNumber.trim()) return;
    setModalError(null);
    try {
      await createClassroom({
        name: newClassroomName.trim(),
        room_number: newRoomNumber.trim(),
        camera_source: newCameraSource.trim() || '0',
        total_capacity: Math.max(10, Number(newCapacity) || 70),
      });
      setNewClassroomName('');
      setNewRoomNumber('');
      setClassroomModalOpen(false);
    } catch (err) {
      setModalError(err instanceof Error ? err.message : 'Failed to create classroom.');
    }
  };

  if (loading) {
    return (
      <div className="space-y-4">
        <Skeleton className="h-14 w-full" rounded="xl" />
        <Skeleton className="h-[460px] w-full" rounded="xl" />
      </div>
    );
  }

  return (
    <div className="space-y-5">
      <Card padding="md">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-4 text-[12px] text-[#6E6E73]">
            <span className="inline-flex items-center gap-1.5 text-[#111111]">
              <span className="w-1.5 h-1.5 rounded-full bg-[#16A34A]" />
              Present
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-1.5 h-1.5 rounded-full bg-[#111111]" />
              Pending
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-1.5 h-1.5 rounded-full bg-[#DC2626]" />
              Below 75%
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2 h-2 rounded border border-[#E5E5E7] bg-white" />
              Empty
            </span>
          </div>

          <div className="flex items-center gap-2">
            <Button
              variant="secondary"
              size="sm"
              disabled={!selectedClassroomId}
              icon={<UserPlus className="w-3.5 h-3.5" strokeWidth={1.5} />}
              onClick={() => setEnrollModalOpen(true)}
            >
              Enroll ({unenrolledStudents.length})
            </Button>
            <Button
              variant="primary"
              size="sm"
              icon={<Plus className="w-3.5 h-3.5" strokeWidth={1.5} />}
              onClick={() => {
                setModalError(null);
                setClassroomModalOpen(true);
              }}
            >
              New Classroom
            </Button>
          </div>
        </div>
      </Card>

      {!selectedClassroom ? (
        <Card>
          <EmptyState
            title="No classroom"
            action={
              <Button variant="primary" size="sm" onClick={() => setClassroomModalOpen(true)}>
                New Classroom
              </Button>
            }
          />
        </Card>
      ) : (
        <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-start">
          <Card className="xl:col-span-9 overflow-hidden">
            <CardHeader
              title={`${selectedClassroom.name} • Room ${selectedClassroom.room_number}`}
              subtitle={`${enrolledStudents.length} / ${seatSlots.length} seats`}
            />

            <div className="p-5 space-y-5 overflow-x-auto">
              <div className="min-w-[680px] flex justify-center">
                <div className="w-64 py-1.5 rounded-lg bg-[#F7F7F8] border border-[#E5E5E7] text-center text-[11px] font-medium uppercase tracking-wider text-[#6E6E73]">
                  Front / Teaching Area
                </div>
              </div>

              <div className="min-w-[680px] space-y-2.5">
                {Array.from({ length: rowCount }, (_, rIdx) => {
                  const rowNum = rIdx + 1;
                  return (
                    <div key={rowNum} className="flex items-center gap-3">
                      <div className="w-12 shrink-0 text-[11px] font-medium text-[#6E6E73] tabular-nums">
                        R{rowNum}
                      </div>

                      <div className="flex-1 grid grid-cols-3 gap-4">
                        {Array.from({ length: benchesPerRow }, (_, bIdx) => {
                          const benchNum = bIdx + 1;
                          return (
                            <div
                              key={benchNum}
                              className="p-1.5 rounded-xl bg-[#F7F7F8] border border-[#E5E5E7] grid grid-cols-3 gap-1.5"
                            >
                              {POSITIONS.map((pos) => {
                                const key = `${rowNum}-${benchNum}-${pos}`;
                                const slot = seatSlots.find((s) => s.key === key)!;
                                const student = seatAssignments.get(key);
                                const state = getSeatState(student);
                                const isSelected = selectedSeat?.key === key;

                                const dotCls =
                                  state === 'verified'
                                    ? 'bg-[#16A34A]'
                                    : state === 'absent'
                                      ? 'bg-[#DC2626]'
                                      : 'bg-[#111111]';

                                return (
                                  <button
                                    key={key}
                                    type="button"
                                    onClick={() => {
                                      setSelectedSeat(slot);
                                      setAssignStudentId(student?.id || '');
                                    }}
                                    className={cn(
                                      'h-11 px-1.5 rounded-lg border text-left flex flex-col justify-center ui-interactive-card',
                                      student
                                        ? 'bg-white border-[#E5E5E7] hover:border-[#111111]'
                                        : 'bg-white/60 border-dashed border-[#E5E5E7] text-[#6E6E73] hover:border-[#111111]',
                                      isSelected && 'ring-2 ring-[#111111]'
                                    )}
                                  >
                                    {student ? (
                                      <>
                                        <div className="flex items-center gap-1 min-w-0">
                                          <span className={`w-1.5 h-1.5 rounded-full shrink-0 ${dotCls}`} />
                                          <span className="font-mono text-[10px] font-semibold text-[#111111] tabular-nums truncate">
                                            {student.roll_number}
                                          </span>
                                        </div>
                                        <span className="text-[10px] text-[#6E6E73] truncate pl-2.5">
                                          {student.full_name.split(' ')[0]}
                                        </span>
                                      </>
                                    ) : (
                                      <span className="text-[10px] text-center uppercase">
                                        {pos[0]}
                                      </span>
                                    )}
                                  </button>
                                );
                              })}
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          </Card>

          {/* Seat Inspector */}
          <Card className="xl:col-span-3">
            <CardHeader
              title="Seat"
              subtitle={
                selectedSeat
                  ? `R${selectedSeat.row_number} • B${selectedSeat.bench_number} • ${selectedSeat.position}`
                  : undefined
              }
              action={
                selectedSeat ? (
                  <button
                    type="button"
                    onClick={() => setSelectedSeat(null)}
                    aria-label="Clear seat"
                    className="text-[#6E6E73] hover:text-[#111111] hover:bg-[#F7F7F8] p-1 rounded-md ui-interactive"
                  >
                    <X className="w-3.5 h-3.5" strokeWidth={1.5} />
                  </button>
                ) : undefined
              }
            />
            <div className="p-4 space-y-4 text-[13px]">
              {!selectedSeat ? (
                <EmptyState compact title="Select a seat" />
              ) : (
                <>
                  {selectedStudent ? (
                    <div className="space-y-3">
                      <div className="p-3.5 rounded-lg bg-[#F7F7F8] border border-[#E5E5E7] space-y-2">
                        <div className="flex items-start justify-between gap-2">
                          <div className="min-w-0">
                            <div className="font-semibold text-[#111111] truncate">
                              {selectedStudent.full_name}
                            </div>
                            <div className="font-mono text-[12px] text-[#6E6E73] tabular-nums">
                              {selectedStudent.roll_number}
                            </div>
                          </div>
                          <Badge tone={selectedStudent.consent_given ? 'success' : 'neutral'}>
                            {selectedStudent.consent_given ? 'Consent' : 'Opt-Out'}
                          </Badge>
                        </div>

                        {selectedSession && selectedAtt && (
                          <div className="pt-2 border-t border-[#E5E5E7] flex justify-between items-center text-[12px]">
                            <span className="text-[#6E6E73]">Presence</span>
                            <span className="font-semibold text-[#111111] tabular-nums">
                              {selectedAtt.presence_percentage}%
                            </span>
                          </div>
                        )}
                      </div>

                      {selectedSession && selectedAtt && (
                        <Button
                          variant="primary"
                          size="sm"
                          className="w-full"
                          onClick={() =>
                            openOverrideModal({
                              student_id: selectedAtt.student_id,
                              student_name: selectedAtt.student_name,
                              roll_number: selectedAtt.roll_number,
                              status: selectedAtt.status,
                              verified_presence_minutes: selectedAtt.verified_presence_minutes,
                              presence_percentage: selectedAtt.presence_percentage,
                              arrival_time: selectedAtt.arrival_time,
                              departure_time: selectedAtt.departure_time,
                            })
                          }
                        >
                          Manual Review
                        </Button>
                      )}
                    </div>
                  ) : (
                    <div className="p-3 rounded-lg bg-[#F7F7F8] border border-[#E5E5E7] text-[12px] text-[#6E6E73]">
                      Empty seat
                    </div>
                  )}

                  <div className="pt-3 border-t border-[#E5E5E7] space-y-2">
                    <label className="block text-[12px] font-medium text-[#111111]">
                      Assign Student
                    </label>
                    <Select
                      value={assignStudentId}
                      onChange={(e) => setAssignStudentId(e.target.value)}
                      containerClassName="w-full"
                    >
                      <option value="">Select student</option>
                      {enrolledStudents.map((stu) => (
                        <option key={stu.id} value={stu.id}>
                          {stu.roll_number} — {stu.full_name}
                        </option>
                      ))}
                    </Select>
                    <Button
                      variant="secondary"
                      size="sm"
                      className="w-full"
                      disabled={!assignStudentId}
                      loading={Boolean(assignStudentId && isActionPending(`seat:${assignStudentId}`))}
                      onClick={handleAssignSeat}
                    >
                      Save Seat
                    </Button>
                  </div>
                </>
              )}
            </div>
          </Card>
        </div>
      )}

      {/* New Classroom Modal */}
      <Modal
        open={classroomModalOpen}
        onClose={() => setClassroomModalOpen(false)}
        title="New Classroom"
      >
        <form onSubmit={handleCreateClassroom} className="space-y-3.5 text-[13px]">
          {modalError && (
            <div className="px-3 py-2 rounded-lg bg-[#F7F7F8] border border-[#E5E5E7] text-[12px] text-[#DC2626]">
              {modalError}
            </div>
          )}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <div>
              <label className="block text-[12px] font-medium text-[#111111] mb-1">Name</label>
              <input
                type="text"
                required
                value={newClassroomName}
                onChange={(e) => setNewClassroomName(e.target.value)}
                placeholder="CS-101"
                className="w-full h-9 px-3 bg-white border border-[#E5E5E7] rounded-lg focus:outline-none focus:border-[#111111]"
              />
            </div>
            <div>
              <label className="block text-[12px] font-medium text-[#111111] mb-1">Room</label>
              <input
                type="text"
                required
                value={newRoomNumber}
                onChange={(e) => setNewRoomNumber(e.target.value)}
                placeholder="402"
                className="w-full h-9 px-3 bg-white border border-[#E5E5E7] rounded-lg focus:outline-none focus:border-[#111111]"
              />
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <div>
              <label className="block text-[12px] font-medium text-[#111111] mb-1">Camera</label>
              <input
                type="text"
                value={newCameraSource}
                onChange={(e) => setNewCameraSource(e.target.value)}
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
                value={newCapacity}
                onChange={(e) => setNewCapacity(Number(e.target.value))}
                className="w-full h-9 px-3 tabular-nums bg-white border border-[#E5E5E7] rounded-lg focus:outline-none focus:border-[#111111]"
              />
            </div>
          </div>

          <div className="flex justify-end gap-2 pt-2">
            <Button variant="ghost" onClick={() => setClassroomModalOpen(false)}>
              Cancel
            </Button>
            <Button type="submit" variant="primary" loading={creatingClassroom}>
              Create Classroom
            </Button>
          </div>
        </form>
      </Modal>

      {/* Enroll Existing Students Modal */}
      <Modal
        open={enrollModalOpen}
        onClose={() => setEnrollModalOpen(false)}
        title="Enroll Students"
        footer={
          <Button variant="secondary" onClick={() => setEnrollModalOpen(false)}>
            Done
          </Button>
        }
      >
        {unenrolledStudents.length === 0 ? (
          <EmptyState compact title="All students enrolled" />
        ) : (
          <div className="divide-y divide-[#E5E5E7] max-h-80 overflow-y-auto">
            {unenrolledStudents.map((stu) => (
              <div key={stu.id} className="py-2.5 flex items-center justify-between gap-3">
                <div className="min-w-0">
                  <div className="text-[13px] font-medium text-[#111111] truncate">
                    {stu.full_name}
                  </div>
                  <div className="font-mono text-[11px] text-[#6E6E73] tabular-nums">
                    {stu.roll_number}
                  </div>
                </div>
                <Button
                  variant="secondary"
                  size="xs"
                  loading={isActionPending(`enroll:${stu.id}`)}
                  onClick={() => enrollExistingStudent(stu.id)}
                >
                  Enroll
                </Button>
              </div>
            ))}
          </div>
        )}
      </Modal>
    </div>
  );
};
