import React, { useEffect, useState } from 'react';
import { useClassroomSession } from '../../context/ClassroomContext';
import { Badge, Button, Modal } from '../ui';

export const ManualOverrideModal: React.FC = () => {
  const {
    overrideTarget,
    closeOverrideModal,
    submitManualOverride,
    teacherName,
    setTeacherName,
    isActionPending,
  } = useClassroomSession();

  const [reason, setReason] = useState('');
  const submitting = isActionPending('override');

  useEffect(() => {
    if (overrideTarget) {
      setReason('');
    }
  }, [overrideTarget]);

  const statusTone =
    overrideTarget?.status === 'PRESENT'
      ? 'success'
      : overrideTarget?.status === 'BELOW_REQUIRED_ATTENDANCE'
        ? 'error'
        : 'neutral';

  return (
    <Modal
      open={Boolean(overrideTarget)}
      onClose={closeOverrideModal}
      title="Manual Attendance Review"
      subtitle={
        overrideTarget
          ? `${overrideTarget.student_name} • ${overrideTarget.roll_number}`
          : undefined
      }
      footer={
        <>
          <Button variant="ghost" onClick={closeOverrideModal} disabled={submitting}>
            Cancel
          </Button>
          <Button
            variant="danger"
            disabled={!reason.trim() || submitting}
            loading={submitting}
            onClick={() => submitManualOverride('BELOW_REQUIRED_ATTENDANCE', reason)}
          >
            Mark Below 75%
          </Button>
          <Button
            variant="primary"
            disabled={!reason.trim() || submitting}
            loading={submitting}
            onClick={() => submitManualOverride('PRESENT', reason)}
          >
            Mark Present
          </Button>
        </>
      }
    >
      {overrideTarget && (
        <div className="space-y-4 text-[13px]">
          <div className="p-3.5 rounded-lg bg-[#F7F7F8] border border-[#E5E5E7] space-y-2">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[12px] text-[#6E6E73]">Status</span>
              <Badge tone={statusTone}>{overrideTarget.status.replace(/_/g, ' ')}</Badge>
            </div>
            <div className="grid grid-cols-2 gap-3 pt-2 border-t border-[#E5E5E7] text-[12px]">
              <div>
                <div className="text-[#6E6E73]">Presence</div>
                <div className="font-semibold text-[#111111] tabular-nums mt-0.5">
                  {overrideTarget.verified_presence_minutes}m ({overrideTarget.presence_percentage}%)
                </div>
              </div>
              <div>
                <div className="text-[#6E6E73]">Window</div>
                <div className="font-mono text-[#111111] tabular-nums mt-0.5">
                  {overrideTarget.arrival_time || '--'} – {overrideTarget.departure_time || '--'}
                </div>
              </div>
            </div>
          </div>

          <div>
            <label className="block text-[12px] font-medium text-[#111111] mb-1">
              Reviewer Name
            </label>
            <input
              type="text"
              value={teacherName}
              onChange={(e) => setTeacherName(e.target.value)}
              placeholder="Teacher"
              className="w-full h-9 px-3 text-[13px] bg-white text-[#111111] border border-[#E5E5E7] rounded-lg focus:outline-none focus:border-[#111111]"
            />
          </div>

          <div>
            <label className="block text-[12px] font-medium text-[#111111] mb-1">
              Reason
            </label>
            <textarea
              value={reason}
              onChange={(e) => setReason(e.target.value)}
              rows={3}
              placeholder="Reason for manual decision..."
              className="w-full p-3 text-[13px] bg-white text-[#111111] border border-[#E5E5E7] rounded-lg focus:outline-none focus:border-[#111111] resize-none"
            />
          </div>
        </div>
      )}
    </Modal>
  );
};
