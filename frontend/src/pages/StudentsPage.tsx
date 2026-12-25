import React, { useMemo, useState } from 'react';
import { Loader2, Plus, Upload } from 'lucide-react';
import { Student } from '../api';
import { useClassroomSession } from '../context/ClassroomContext';
import {
  Badge,
  Button,
  Card,
  CardHeader,
  Drawer,
  EmptyState,
  Modal,
  SearchInput,
  Select,
  Skeleton,
} from '../components/ui';

export const StudentsPage: React.FC = () => {
  const {
    loading,
    isActionPending,
    allStudents,
    enrolledStudents,
    selectedClassroom,
    selectedClassroomId,
    selectedSession,
    combinedAttendanceRows,
    createAndEnrollStudent,
    enrollExistingStudent,
    toggleStudentConsent,
    enrollStudentFacePhoto,
    openOverrideModal,
  } = useClassroomSession();

  const [searchQuery, setSearchQuery] = useState('');
  const [scopeFilter, setScopeFilter] = useState<'classroom' | 'all'>('all');
  const [consentFilter, setConsentFilter] = useState<'all' | 'consented' | 'opted_out'>('all');

  const [selectedStudentId, setSelectedStudentId] = useState<string | null>(null);
  const [createModalOpen, setCreateModalOpen] = useState(false);
  const [revokeConfirmTarget, setRevokeConfirmTarget] = useState<Student | null>(null);
  const [feedbackMsg, setFeedbackMsg] = useState<string | null>(null);

  const [newRollNumber, setNewRollNumber] = useState('');
  const [newFullName, setNewFullName] = useState('');
  const [newEmail, setNewEmail] = useState('');
  const [newConsent, setNewConsent] = useState(true);
  const [newPhoto, setNewPhoto] = useState<File | null>(null);
  const [modalError, setModalError] = useState<string | null>(null);

  const creatingStudent = isActionPending('createStudent');

  const enrolledIdSet = useMemo(
    () => new Set(enrolledStudents.map((s) => s.id)),
    [enrolledStudents]
  );

  const attendanceMap = useMemo(
    () => new Map(combinedAttendanceRows.map((a) => [a.student_id, a])),
    [combinedAttendanceRows]
  );

  const filteredStudents = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return allStudents.filter((s) => {
      if (scopeFilter === 'classroom' && !enrolledIdSet.has(s.id)) return false;
      if (consentFilter === 'consented' && !s.consent_given) return false;
      if (consentFilter === 'opted_out' && s.consent_given) return false;
      if (q) {
        const matchRoll = s.roll_number.toLowerCase().includes(q);
        const matchName = s.full_name.toLowerCase().includes(q);
        const matchEmail = (s.email || '').toLowerCase().includes(q);
        if (!matchRoll && !matchName && !matchEmail) return false;
      }
      return true;
    });
  }, [allStudents, consentFilter, enrolledIdSet, scopeFilter, searchQuery]);

  const drawerStudent = useMemo(
    () => allStudents.find((s) => s.id === selectedStudentId) || null,
    [allStudents, selectedStudentId]
  );

  const drawerAttendance = drawerStudent ? attendanceMap.get(drawerStudent.id) : undefined;

  const handleCreateSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newRollNumber.trim() || !newFullName.trim()) return;
    setModalError(null);
    try {
      await createAndEnrollStudent({
        roll_number: newRollNumber,
        full_name: newFullName,
        email: newEmail,
        consent_given: newConsent,
        alternative_attendance_mode: 'MANUAL_REVIEW',
        photo: newConsent ? newPhoto : null,
      });
      setNewRollNumber('');
      setNewFullName('');
      setNewEmail('');
      setNewConsent(true);
      setNewPhoto(null);
      setCreateModalOpen(false);
      setFeedbackMsg('Student saved.');
    } catch (err) {
      setModalError(err instanceof Error ? err.message : 'Failed to create student.');
    }
  };

  const handleFaceUpload = async (studentId: string, file: File | undefined) => {
    if (!file) return;
    setFeedbackMsg(null);
    try {
      await enrollStudentFacePhoto(studentId, file);
      setFeedbackMsg('Face photo enrolled.');
    } catch {
      // handled globally
    }
  };

  const handleConsentAction = async (student: Student) => {
    if (student.consent_given) {
      setRevokeConfirmTarget(student);
      return;
    }
    const res = await toggleStudentConsent(student);
    if (res) {
      setFeedbackMsg(`Consent granted for ${student.full_name}.`);
    }
  };

  const confirmRevokeConsent = async () => {
    if (!revokeConfirmTarget) return;
    const target = revokeConfirmTarget;
    setRevokeConfirmTarget(null);
    const res = await toggleStudentConsent(target);
    if (res) {
      setFeedbackMsg(
        `Consent revoked (${res.purged_embeddings ?? 0} embedding(s) purged).`
      );
    }
  };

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
          <div className="flex flex-wrap items-center gap-2.5 flex-1 min-w-[260px]">
            <SearchInput
              value={searchQuery}
              onChange={setSearchQuery}
              placeholder="Search students"
              containerClassName="w-full sm:w-60"
            />
            <Select
              aria-label="Scope"
              value={scopeFilter}
              onChange={(e) => setScopeFilter(e.target.value as 'classroom' | 'all')}
              containerClassName="w-40"
            >
              <option value="all">All ({allStudents.length})</option>
              <option value="classroom">
                {selectedClassroom ? `${selectedClassroom.name} (${enrolledStudents.length})` : 'Enrolled'}
              </option>
            </Select>
            <Select
              aria-label="Consent"
              value={consentFilter}
              onChange={(e) =>
                setConsentFilter(e.target.value as 'all' | 'consented' | 'opted_out')
              }
              containerClassName="w-36"
            >
              <option value="all">All Consent</option>
              <option value="consented">Consented</option>
              <option value="opted_out">Opted Out</option>
            </Select>
          </div>

          <Button
            variant="primary"
            size="sm"
            icon={<Plus className="w-3.5 h-3.5" strokeWidth={1.5} />}
            onClick={() => {
              setModalError(null);
              setCreateModalOpen(true);
            }}
          >
            Add Student
          </Button>
        </div>

        {feedbackMsg && (
          <div className="mt-3 pt-3 border-t border-[#E5E5E7] flex items-center justify-between text-[12px] text-[#111111] animate-slide-down">
            <span>{feedbackMsg}</span>
            <button
              type="button"
              onClick={() => setFeedbackMsg(null)}
              className="text-[#6E6E73] hover:text-[#111111] text-[11px] transition-[color,transform] duration-150 ease-apple active:scale-[0.96]"
            >
              Dismiss
            </button>
          </div>
        )}
      </Card>

      <Card className="overflow-hidden">
        <CardHeader
          title="Students"
          action={
            <span className="text-[12px] text-[#6E6E73] tabular-nums">
              {filteredStudents.length}
            </span>
          }
        />

        {filteredStudents.length === 0 ? (
          <EmptyState
            title="No students"
            action={
              <Button
                variant="primary"
                size="sm"
                icon={<Plus className="w-3.5 h-3.5" strokeWidth={1.5} />}
                onClick={() => {
                  setModalError(null);
                  setCreateModalOpen(true);
                }}
              >
                Add Student
              </Button>
            }
          />
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-[13px]">
              <thead>
                <tr className="bg-[#F7F7F8] border-b border-[#E5E5E7] text-[11px] font-medium uppercase tracking-wider text-[#6E6E73]">
                  <th className="py-3 px-5">Roll No</th>
                  <th className="py-3 px-4">Name</th>
                  <th className="py-3 px-4">Consent</th>
                  <th className="py-3 px-4">Face</th>
                  <th className="py-3 px-4">Attendance</th>
                  <th className="py-3 px-5 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#E5E5E7]">
                {filteredStudents.map((student) => {
                  const isEnrolled = enrolledIdSet.has(student.id);
                  const att = attendanceMap.get(student.id);
                  const enrolling = isActionPending(`enroll:${student.id}`);
                  const uploadingFace = isActionPending(`face:${student.id}`);
                  const updatingConsent = isActionPending(`consent:${student.id}`);

                  return (
                    <tr
                      key={student.id}
                      onClick={() => setSelectedStudentId(student.id)}
                      className="hover:bg-[#F7F7F8] active:bg-[#EFEFF1]/70 ui-row cursor-pointer"
                    >
                      <td className="py-3 px-5 font-mono text-[12px] text-[#111111] tabular-nums whitespace-nowrap">
                        {student.roll_number}
                      </td>
                      <td className="py-3 px-4">
                        <div className="flex items-center gap-2">
                          <span className="font-medium text-[#111111]">{student.full_name}</span>
                          {selectedClassroom && isEnrolled && (
                            <span className="text-[11px] px-1.5 py-0.5 rounded bg-[#F7F7F8] border border-[#E5E5E7] text-[#6E6E73]">
                              Enrolled
                            </span>
                          )}
                        </div>
                      </td>
                      <td className="py-3 px-4 whitespace-nowrap">
                        <Badge tone={student.consent_given ? 'success' : 'neutral'}>
                          {student.consent_given ? 'Granted' : 'Opted Out'}
                        </Badge>
                      </td>
                      <td className="py-3 px-4 whitespace-nowrap">
                        {!student.consent_given ? (
                          <span className="text-[12px] text-[#6E6E73]">Disabled</span>
                        ) : student.face_enrolled ? (
                          <Badge tone="success">Enrolled</Badge>
                        ) : (
                          <Badge tone="neutral">Missing</Badge>
                        )}
                      </td>
                      <td className="py-3 px-4 whitespace-nowrap">
                        {!selectedSession || !isEnrolled || !att ? (
                          <span className="text-[12px] text-[#6E6E73]">—</span>
                        ) : (
                          <div className="flex items-center gap-2">
                            <Badge
                              tone={
                                att.status === 'PRESENT'
                                  ? 'success'
                                  : att.status === 'BELOW_REQUIRED_ATTENDANCE'
                                    ? 'error'
                                    : 'neutral'
                              }
                            >
                              {att.status === 'PRESENT'
                                ? 'Present'
                                : att.status === 'NEEDS_MANUAL_REVIEW'
                                  ? 'Review'
                                  : 'Below 75%'}
                            </Badge>
                            <span className="text-[12px] text-[#6E6E73] tabular-nums">
                              {att.presence_percentage}%
                            </span>
                          </div>
                        )}
                      </td>
                      <td
                        className="py-3 px-5 text-right whitespace-nowrap"
                        onClick={(e) => e.stopPropagation()}
                      >
                        <div className="inline-flex items-center gap-2">
                          {selectedClassroomId && !isEnrolled && (
                            <Button
                              variant="secondary"
                              size="xs"
                              loading={enrolling}
                              onClick={() => enrollExistingStudent(student.id)}
                            >
                              Enroll
                            </Button>
                          )}

                          {student.consent_given && (
                            <label
                              className={`inline-flex items-center gap-1.5 h-7 px-2.5 rounded-lg border border-[#E5E5E7] bg-white hover:bg-[#F7F7F8] text-[12px] font-medium text-[#111111] ui-interactive ${
                                uploadingFace ? 'opacity-50 pointer-events-none' : 'cursor-pointer'
                              }`}
                            >
                              {uploadingFace ? (
                                <Loader2 className="w-3 h-3 animate-spin" strokeWidth={1.5} />
                              ) : (
                                <Upload className="w-3 h-3 text-[#6E6E73]" strokeWidth={1.5} />
                              )}
                              <span>{student.face_enrolled ? 'Photo' : 'Upload Photo'}</span>
                              <input
                                type="file"
                                accept="image/*"
                                className="hidden"
                                disabled={uploadingFace}
                                onChange={(e) => {
                                  const f = e.target.files?.[0];
                                  e.target.value = '';
                                  handleFaceUpload(student.id, f);
                                }}
                              />
                            </label>
                          )}

                          <Button
                            variant={student.consent_given ? 'danger' : 'secondary'}
                            size="xs"
                            loading={updatingConsent}
                            onClick={() => handleConsentAction(student)}
                          >
                            {student.consent_given ? 'Revoke' : 'Grant'}
                          </Button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </Card>

      {/* Student Profile Drawer */}
      <Drawer
        open={Boolean(drawerStudent)}
        onClose={() => setSelectedStudentId(null)}
        title={drawerStudent ? drawerStudent.full_name : 'Student'}
        subtitle={drawerStudent ? `Roll ${drawerStudent.roll_number}` : undefined}
        footer={
          <Button variant="secondary" onClick={() => setSelectedStudentId(null)}>
            Close
          </Button>
        }
      >
        {drawerStudent && (
          <div className="space-y-4 text-[13px]">
            <div className="p-4 rounded-xl bg-[#F7F7F8] border border-[#E5E5E7] space-y-3">
              <div className="flex items-center justify-between gap-2">
                <span className="font-medium text-[#111111]">Biometric Consent</span>
                <Badge tone={drawerStudent.consent_given ? 'success' : 'neutral'}>
                  {drawerStudent.consent_given ? 'Granted' : 'Opted Out'}
                </Badge>
              </div>
              <div className="text-[12px] text-[#6E6E73]">
                Mode: {drawerStudent.consent_given ? 'ArcFace Verification' : drawerStudent.alternative_attendance_mode}
              </div>

              <div className="flex flex-wrap items-center gap-2">
                {drawerStudent.consent_given && (
                  <label className="inline-flex items-center gap-1.5 h-8 px-3 rounded-lg border border-[#E5E5E7] bg-white hover:bg-[#F7F7F8] text-[12px] font-medium text-[#111111] cursor-pointer ui-interactive">
                    <Upload className="w-3.5 h-3.5 text-[#6E6E73]" strokeWidth={1.5} />
                    <span>{drawerStudent.face_enrolled ? 'Replace Photo' : 'Upload Photo'}</span>
                    <input
                      type="file"
                      accept="image/*"
                      className="hidden"
                      disabled={isActionPending(`face:${drawerStudent.id}`)}
                      onChange={(e) => {
                        const f = e.target.files?.[0];
                        e.target.value = '';
                        handleFaceUpload(drawerStudent.id, f);
                      }}
                    />
                  </label>
                )}

                <Button
                  variant={drawerStudent.consent_given ? 'danger' : 'primary'}
                  size="sm"
                  loading={isActionPending(`consent:${drawerStudent.id}`)}
                  onClick={() => handleConsentAction(drawerStudent)}
                >
                  {drawerStudent.consent_given ? 'Revoke' : 'Grant'}
                </Button>
              </div>
            </div>

            <div className="p-4 rounded-xl bg-white border border-[#E5E5E7] space-y-3">
              <div className="flex items-center justify-between">
                <span className="font-medium text-[#111111]">Session Presence</span>
                {selectedSession && (
                  <span className="text-[12px] text-[#6E6E73] truncate max-w-[160px]">
                    {selectedSession.subject_title}
                  </span>
                )}
              </div>

              {!selectedSession || !drawerAttendance ? (
                <div className="space-y-2">
                  <p className="text-[12px] text-[#6E6E73]">No record in selected session</p>
                  {selectedClassroomId && !enrolledIdSet.has(drawerStudent.id) && (
                    <Button
                      variant="secondary"
                      size="sm"
                      loading={isActionPending(`enroll:${drawerStudent.id}`)}
                      onClick={() => enrollExistingStudent(drawerStudent.id)}
                    >
                      Enroll in Classroom
                    </Button>
                  )}
                </div>
              ) : (
                <div className="space-y-3">
                  <div className="grid grid-cols-2 gap-2.5 text-[12px]">
                    <div className="p-2.5 rounded-lg bg-[#F7F7F8] border border-[#E5E5E7]">
                      <div className="text-[#6E6E73]">Verified</div>
                      <div className="font-semibold text-[#111111] tabular-nums mt-0.5">
                        {drawerAttendance.verified_presence_minutes}m ({drawerAttendance.presence_percentage}%)
                      </div>
                    </div>
                    <div className="p-2.5 rounded-lg bg-[#F7F7F8] border border-[#E5E5E7]">
                      <div className="text-[#6E6E73]">Status</div>
                      <div className="mt-1">
                        <Badge
                          tone={
                            drawerAttendance.status === 'PRESENT'
                              ? 'success'
                              : drawerAttendance.status === 'BELOW_REQUIRED_ATTENDANCE'
                                ? 'error'
                                : 'neutral'
                          }
                        >
                          {drawerAttendance.status.replace(/_/g, ' ')}
                        </Badge>
                      </div>
                    </div>
                  </div>

                  <Button
                    variant="primary"
                    size="sm"
                    className="w-full"
                    onClick={() =>
                      openOverrideModal({
                        student_id: drawerAttendance.student_id,
                        student_name: drawerAttendance.student_name,
                        roll_number: drawerAttendance.roll_number,
                        status: drawerAttendance.status,
                        verified_presence_minutes: drawerAttendance.verified_presence_minutes,
                        presence_percentage: drawerAttendance.presence_percentage,
                        arrival_time: drawerAttendance.arrival_time,
                        departure_time: drawerAttendance.departure_time,
                      })
                    }
                  >
                    Manual Review
                  </Button>
                </div>
              )}
            </div>
          </div>
        )}
      </Drawer>

      {/* Create & Enroll Student Modal */}
      <Modal
        open={createModalOpen}
        onClose={() => setCreateModalOpen(false)}
        title="Add Student"
      >
        <form onSubmit={handleCreateSubmit} className="space-y-3.5 text-[13px]">
          {modalError && (
            <div className="px-3 py-2 rounded-lg bg-[#F7F7F8] border border-[#E5E5E7] text-[12px] text-[#DC2626]">
              {modalError}
            </div>
          )}

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <div>
              <label className="block text-[12px] font-medium text-[#111111] mb-1">
                Roll Number
              </label>
              <input
                type="text"
                required
                value={newRollNumber}
                onChange={(e) => setNewRollNumber(e.target.value)}
                placeholder="CS-01"
                className="w-full h-9 px-3 bg-white border border-[#E5E5E7] rounded-lg focus:outline-none focus:border-[#111111]"
              />
            </div>

            <div>
              <label className="block text-[12px] font-medium text-[#111111] mb-1">
                Full Name
              </label>
              <input
                type="text"
                required
                value={newFullName}
                onChange={(e) => setNewFullName(e.target.value)}
                placeholder="Aarav Mehta"
                className="w-full h-9 px-3 bg-white border border-[#E5E5E7] rounded-lg focus:outline-none focus:border-[#111111]"
              />
            </div>
          </div>

          <div>
            <label className="block text-[12px] font-medium text-[#111111] mb-1">
              Email (Optional)
            </label>
            <input
              type="email"
              value={newEmail}
              onChange={(e) => setNewEmail(e.target.value)}
              placeholder="student@university.edu"
              className="w-full h-9 px-3 bg-white border border-[#E5E5E7] rounded-lg focus:outline-none focus:border-[#111111]"
            />
          </div>

          <label className="flex items-center gap-2.5 p-3 rounded-lg bg-[#F7F7F8] border border-[#E5E5E7] cursor-pointer">
            <input
              type="checkbox"
              checked={newConsent}
              onChange={(e) => setNewConsent(e.target.checked)}
              className="rounded border-[#E5E5E7] text-[#111111] focus:ring-[#111111]"
            />
            <span className="text-[12px] font-medium text-[#111111]">
              Biometric consent granted
            </span>
          </label>

          {newConsent && (
            <div>
              <label className="block text-[12px] font-medium text-[#111111] mb-1">
                Reference Photo (Optional)
              </label>
              <input
                type="file"
                accept="image/*"
                onChange={(e) => setNewPhoto(e.target.files?.[0] || null)}
                className="block w-full text-[12px] text-[#6E6E73] file:mr-3 file:py-1.5 file:px-3 file:rounded-lg file:border file:border-[#E5E5E7] file:text-[12px] file:font-medium file:bg-white file:text-[#111111] hover:file:bg-[#F7F7F8]"
              />
            </div>
          )}

          <div className="flex items-center justify-end gap-2 pt-2">
            <Button variant="ghost" onClick={() => setCreateModalOpen(false)}>
              Cancel
            </Button>
            <Button type="submit" variant="primary" loading={creatingStudent}>
              Create &amp; Enroll
            </Button>
          </div>
        </form>
      </Modal>

      {/* Revoke Consent Confirmation */}
      <Modal
        open={Boolean(revokeConfirmTarget)}
        onClose={() => setRevokeConfirmTarget(null)}
        title="Revoke Consent"
        subtitle={
          revokeConfirmTarget
            ? `${revokeConfirmTarget.full_name} • ${revokeConfirmTarget.roll_number}`
            : undefined
        }
        footer={
          <>
            <Button variant="ghost" onClick={() => setRevokeConfirmTarget(null)}>
              Cancel
            </Button>
            <Button variant="danger" onClick={confirmRevokeConsent}>
              Revoke &amp; Purge
            </Button>
          </>
        }
      >
        <p className="text-[13px] text-[#6E6E73]">
          Revoking consent purges stored facial embeddings and switches to manual review.
        </p>
      </Modal>
    </div>
  );
};
