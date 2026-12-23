import React, { useCallback, useEffect, useState } from 'react';
import { Plus, RefreshCw } from 'lucide-react';
import { api, DashboardSummary, HealthResponse } from '../api';
import { useClassroomSession } from '../context/ClassroomContext';
import { Badge, Button, Card, CardHeader } from '../components/ui';

export const SettingsPage: React.FC = () => {
  const {
    classrooms,
    selectedClassroomId,
    setSelectedClassroomId,
    createClassroom,
    isActionPending,
    teacherName,
    setTeacherName,
    authUser,
    signOut,
  } = useClassroomSession();

  const [newName, setNewName] = useState('');
  const [newRoom, setNewRoom] = useState('');
  const [newCam, setNewCam] = useState('0');
  const [newCap, setNewCap] = useState(70);
  const [createMsg, setCreateMsg] = useState<string | null>(null);

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [summary, setSummary] = useState<DashboardSummary | null>(null);
  const [checkingHealth, setCheckingHealth] = useState(false);
  const [healthError, setHealthError] = useState<string | null>(null);

  const creatingClassroom = isActionPending('createClassroom');

  const checkSystemStatus = useCallback(async () => {
    setCheckingHealth(true);
    setHealthError(null);
    try {
      const [h, s] = await Promise.all([api.getHealth(), api.getDashboardSummary()]);
      setHealth(h);
      setSummary(s);
    } catch (err) {
      setHealth(null);
      setSummary(null);
      setHealthError(err instanceof Error ? err.message : 'Backend unavailable');
    } finally {
      setCheckingHealth(false);
    }
  }, []);

  useEffect(() => {
    checkSystemStatus();
  }, [checkSystemStatus]);

  const handleAddClassroom = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newName.trim() || !newRoom.trim()) return;
    setCreateMsg(null);
    try {
      await createClassroom({
        name: newName.trim(),
        room_number: newRoom.trim(),
        camera_source: newCam.trim() || '0',
        total_capacity: Math.max(10, Number(newCap) || 70),
      });
      setNewName('');
      setNewRoom('');
      setCreateMsg('Classroom created.');
    } catch {
      // handled globally
    }
  };

  return (
    <div className="space-y-5">
      {/* Classroom Management */}
      <Card>
        <CardHeader title="Classrooms" />
        <div className="p-5 space-y-5">
          {classrooms.length > 0 && (
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
              {classrooms.map((cls) => {
                const isSelected = cls.id === selectedClassroomId;
                return (
                  <button
                    key={cls.id}
                    type="button"
                    onClick={() => setSelectedClassroomId(cls.id)}
                    className={`p-3.5 rounded-xl border text-left transition-all duration-150 ${
                      isSelected
                        ? 'bg-[#F7F7F8] border-[#111111]'
                        : 'bg-white border-[#E5E5E7] hover:bg-[#F7F7F8]'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[13px] font-semibold text-[#111111] truncate">
                        {cls.name}
                      </span>
                      {isSelected && <Badge tone="success">Active</Badge>}
                    </div>
                    <div className="text-[12px] text-[#6E6E73] mt-1 tabular-nums">
                      Room {cls.room_number} • Cap {cls.total_capacity} • Cam {cls.camera_source}
                    </div>
                  </button>
                );
              })}
            </div>
          )}

          <form
            onSubmit={handleAddClassroom}
            className="pt-4 border-t border-[#E5E5E7] space-y-3"
          >
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
              <div>
                <label className="block text-[11px] font-medium text-[#6E6E73] mb-1">
                  Classroom Name
                </label>
                <input
                  type="text"
                  required
                  value={newName}
                  onChange={(e) => setNewName(e.target.value)}
                  placeholder="CS-101"
                  className="w-full h-8 px-3 text-[13px] bg-white border border-[#E5E5E7] rounded-lg focus:outline-none focus:border-[#111111]"
                />
              </div>
              <div>
                <label className="block text-[11px] font-medium text-[#6E6E73] mb-1">
                  Room Number
                </label>
                <input
                  type="text"
                  required
                  value={newRoom}
                  onChange={(e) => setNewRoom(e.target.value)}
                  placeholder="402"
                  className="w-full h-8 px-3 text-[13px] bg-white border border-[#E5E5E7] rounded-lg focus:outline-none focus:border-[#111111]"
                />
              </div>
              <div>
                <label className="block text-[11px] font-medium text-[#6E6E73] mb-1">
                  Camera Source
                </label>
                <input
                  type="text"
                  value={newCam}
                  onChange={(e) => setNewCam(e.target.value)}
                  placeholder="0"
                  className="w-full h-8 px-3 text-[13px] bg-white border border-[#E5E5E7] rounded-lg focus:outline-none focus:border-[#111111]"
                />
              </div>
              <div>
                <label className="block text-[11px] font-medium text-[#6E6E73] mb-1">
                  Capacity
                </label>
                <input
                  type="number"
                  min={10}
                  max={120}
                  value={newCap}
                  onChange={(e) => setNewCap(Number(e.target.value))}
                  className="w-full h-8 px-3 text-[13px] tabular-nums bg-white border border-[#E5E5E7] rounded-lg focus:outline-none focus:border-[#111111]"
                />
              </div>
            </div>
            <div className="flex items-center justify-between gap-3">
              <span className="text-[12px] text-[#111111]">{createMsg}</span>
              <Button
                type="submit"
                variant="primary"
                size="sm"
                loading={creatingClassroom}
                icon={<Plus className="w-3.5 h-3.5" strokeWidth={1.5} />}
              >
                Create Classroom
              </Button>
            </div>
          </form>
        </div>
      </Card>

      {/* Biometric & Privacy Defaults */}
      <Card>
        <CardHeader title="Privacy & Attendance Policy" />
        <div className="p-5 grid grid-cols-1 md:grid-cols-2 gap-4 text-[12px]">
          <div className="p-4 rounded-xl bg-[#F7F7F8] border border-[#E5E5E7] space-y-1">
            <div className="font-semibold text-[#111111]">Consent &amp; Purge</div>
            <p className="text-[#6E6E73]">
              Revoking consent immediately deletes stored facial embeddings.
            </p>
          </div>
          <div className="p-4 rounded-xl bg-[#F7F7F8] border border-[#E5E5E7] space-y-1">
            <div className="font-semibold text-[#111111]">75% Verified Presence</div>
            <p className="text-[#6E6E73]">
              Opted-out students use MANUAL_REVIEW without academic penalty.
            </p>
          </div>
        </div>
      </Card>

      {/* Teacher Profile */}
      <Card>
        <CardHeader title="Teacher Profile" />
        <div className="p-5 flex flex-wrap items-end justify-between gap-4 text-[13px]">
          <div className="w-full sm:w-80">
            <label className="block text-[12px] font-medium text-[#111111] mb-1">
              Reviewer Name
            </label>
            <input
              type="text"
              value={teacherName}
              onChange={(e) => setTeacherName(e.target.value)}
              placeholder="Teacher"
              className="w-full h-9 px-3 bg-white border border-[#E5E5E7] rounded-lg focus:outline-none focus:border-[#111111]"
            />
          </div>

          {authUser && (
            <div className="flex items-center gap-3 px-3.5 py-2 rounded-lg bg-[#F7F7F8] border border-[#E5E5E7] text-[12px]">
              <span className="font-medium text-[#111111]">{authUser.email}</span>
              <Button variant="ghost" size="xs" onClick={signOut}>
                Sign Out
              </Button>
            </div>
          )}
        </div>
      </Card>

      {/* System Status */}
      <Card>
        <CardHeader
          title="System Status"
          action={
            <Button
              variant="secondary"
              size="xs"
              loading={checkingHealth}
              icon={<RefreshCw className="w-3.5 h-3.5" strokeWidth={1.5} />}
              onClick={checkSystemStatus}
            >
              Check
            </Button>
          }
        />
        <div className="p-5 space-y-3 text-[13px]">
          {healthError ? (
            <div className="p-3 rounded-lg bg-[#F7F7F8] border border-[#E5E5E7] text-[12px] text-[#DC2626]">
              {healthError}
            </div>
          ) : (
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
              <div className="p-3.5 rounded-xl bg-[#F7F7F8] border border-[#E5E5E7]">
                <div className="text-[11px] text-[#6E6E73]">API</div>
                <div className="mt-1">
                  <Badge tone={health?.status === 'UP' ? 'success' : 'error'}>
                    {health?.status || 'Checking'}
                  </Badge>
                </div>
              </div>
              <div className="p-3.5 rounded-xl bg-[#F7F7F8] border border-[#E5E5E7]">
                <div className="text-[11px] text-[#6E6E73]">Database</div>
                <div className="mt-1">
                  <Badge tone={health?.database === 'CONNECTED' ? 'success' : 'error'}>
                    {health?.database || 'Checking'}
                  </Badge>
                </div>
              </div>
              <div className="p-3.5 rounded-xl bg-[#F7F7F8] border border-[#E5E5E7]">
                <div className="text-[11px] text-[#6E6E73]">Active Sessions</div>
                <div className="text-[16px] font-semibold text-[#111111] tabular-nums mt-0.5">
                  {summary?.active_sessions ?? 0}
                </div>
              </div>
            </div>
          )}
        </div>
      </Card>
    </div>
  );
};
