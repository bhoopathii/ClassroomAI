import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Bell, LogIn, LogOut, Menu, RefreshCw, User } from 'lucide-react';
import { useClassroomSession } from '../../context/ClassroomContext';
import { NAV_ITEMS } from '../../types/navigation';
import { Badge, Button, cn, Modal, Select } from '../ui';

interface TopBarProps {
  onOpenMobileMenu: () => void;
}

export const TopBar: React.FC<TopBarProps> = ({ onOpenMobileMenu }) => {
  const {
    activePage,
    setActivePage,
    classrooms,
    selectedClassroomId,
    setSelectedClassroomId,
    selectedSession,
    liveCamStatus,
    reviewQueue,
    attendanceStats,
    allStudents,
    enrolledStudents,
    refreshAll,
    loading,
    sessionLoading,
    teacherName,
    setTeacherName,
    authUser,
    signIn,
    registerTeacher,
    signOut,
  } = useClassroomSession();

  const [notifOpen, setNotifOpen] = useState(false);
  const [notifMounted, setNotifMounted] = useState(false);
  const [notifVisible, setNotifVisible] = useState(false);
  const [profileOpen, setProfileOpen] = useState(false);
  const [profileMounted, setProfileMounted] = useState(false);
  const [profileVisible, setProfileVisible] = useState(false);

  useEffect(() => {
    if (notifOpen) {
      setNotifMounted(true);
      let raf1 = 0;
      let raf2 = 0;
      raf1 = requestAnimationFrame(() => {
        raf2 = requestAnimationFrame(() => setNotifVisible(true));
      });
      return () => {
        cancelAnimationFrame(raf1);
        cancelAnimationFrame(raf2);
      };
    }
    setNotifVisible(false);
    const timer = window.setTimeout(() => setNotifMounted(false), 170);
    return () => window.clearTimeout(timer);
  }, [notifOpen]);

  useEffect(() => {
    if (profileOpen) {
      setProfileMounted(true);
      let raf1 = 0;
      let raf2 = 0;
      raf1 = requestAnimationFrame(() => {
        raf2 = requestAnimationFrame(() => setProfileVisible(true));
      });
      return () => {
        cancelAnimationFrame(raf1);
        cancelAnimationFrame(raf2);
      };
    }
    setProfileVisible(false);
    const timer = window.setTimeout(() => setProfileMounted(false), 170);
    return () => window.clearTimeout(timer);
  }, [profileOpen]);
  const [authModalOpen, setAuthModalOpen] = useState(false);
  const [authMode, setAuthMode] = useState<'login' | 'register'>('login');
  const [authEmail, setAuthEmail] = useState('');
  const [authPassword, setAuthPassword] = useState('');
  const [authFullName, setAuthFullName] = useState('');
  const [authError, setAuthError] = useState<string | null>(null);
  const [authSubmitting, setAuthSubmitting] = useState(false);

  const notifRef = useRef<HTMLDivElement | null>(null);
  const profileRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const handleOutside = (e: MouseEvent) => {
      if (notifRef.current && !notifRef.current.contains(e.target as Node)) {
        setNotifOpen(false);
      }
      if (profileRef.current && !profileRef.current.contains(e.target as Node)) {
        setProfileOpen(false);
      }
    };
    document.addEventListener('mousedown', handleOutside);
    return () => document.removeEventListener('mousedown', handleOutside);
  }, []);

  const currentNav = NAV_ITEMS.find((item) => item.key === activePage) || NAV_ITEMS[0];

  const todayFormatted = useMemo(() => {
    return new Date().toLocaleDateString(undefined, {
      month: 'short',
      day: 'numeric',
      year: 'numeric',
    });
  }, []);

  const notifications = useMemo(() => {
    const items: Array<{
      id: string;
      title: string;
      targetPage: typeof activePage;
      isLive?: boolean;
    }> = [];

    if (selectedSession?.status === 'ACTIVE') {
      items.push({
        id: 'active-session',
        title: `Live: ${selectedSession.subject_title}`,
        targetPage: 'live',
        isLive: liveCamStatus === 'active',
      });
    }

    const uncertainCount = reviewQueue?.uncertain_tracks?.length || 0;
    if (uncertainCount > 0) {
      items.push({
        id: 'uncertain-tracks',
        title: `${uncertainCount} unverified track${uncertainCount === 1 ? '' : 's'}`,
        targetPage: 'live',
      });
    }

    if (selectedSession && attendanceStats.reviewCount > 0) {
      items.push({
        id: 'manual-reviews',
        title: `${attendanceStats.reviewCount} pending review${attendanceStats.reviewCount === 1 ? '' : 's'}`,
        targetPage: 'attendance',
      });
    }

    const enrolledIds = new Set(enrolledStudents.map((e) => e.id));
    const missingPhotos = allStudents.filter(
      (s) => enrolledIds.has(s.id) && s.consent_given && !s.face_enrolled
    ).length;

    if (missingPhotos > 0) {
      items.push({
        id: 'missing-photos',
        title: `${missingPhotos} photo${missingPhotos === 1 ? '' : 's'} needed`,
        targetPage: 'students',
      });
    }

    return items;
  }, [
    allStudents,
    attendanceStats.reviewCount,
    enrolledStudents,
    liveCamStatus,
    reviewQueue?.uncertain_tracks?.length,
    selectedSession,
  ]);

  const handleAuthSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setAuthError(null);
    setAuthSubmitting(true);
    try {
      if (authMode === 'login') {
        await signIn(authEmail.trim(), authPassword);
      } else {
        await registerTeacher(authEmail.trim(), authPassword, authFullName.trim());
      }
      setAuthModalOpen(false);
      setAuthPassword('');
    } catch (err) {
      setAuthError(err instanceof Error ? err.message : 'Sign-in failed.');
    } finally {
      setAuthSubmitting(false);
    }
  };

  return (
    <>
      <header className="sticky top-0 z-20 h-14 bg-white border-b border-[#E5E5E7] px-4 sm:px-6 flex items-center justify-between gap-3 no-print">
        <div className="flex items-center gap-3 min-w-0">
          <button
            type="button"
            onClick={onOpenMobileMenu}
            aria-label="Open navigation menu"
            className="md:hidden p-1.5 -ml-1 rounded-lg text-[#111111] hover:bg-[#F7F7F8] ui-interactive"
          >
            <Menu className="w-5 h-5" strokeWidth={1.5} />
          </button>

          <h1
            key={activePage}
            className="text-[18px] font-semibold tracking-[-0.02em] text-[#111111] truncate animate-fade-in"
          >
            {currentNav.label}
          </h1>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <div className="hidden sm:block w-48 lg:w-52">
            <Select
              aria-label="Select classroom"
              value={selectedClassroomId}
              onChange={(e) => setSelectedClassroomId(e.target.value)}
              containerClassName="w-full"
            >
              {classrooms.length === 0 && <option value="">No classrooms</option>}
              {classrooms.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.name} • {c.room_number}
                </option>
              ))}
            </Select>
          </div>

          <div className="hidden lg:flex items-center">
            {selectedSession?.status === 'ACTIVE' ? (
              <Badge tone="success" pulse>
                LIVE
              </Badge>
            ) : (
              <span className="px-2.5 h-8 inline-flex items-center rounded-lg border border-[#E5E5E7] bg-[#F7F7F8] text-[12px] text-[#6E6E73] tabular-nums">
                {todayFormatted}
              </span>
            )}
          </div>

          <Button
            variant="ghost"
            size="sm"
            onClick={() => refreshAll()}
            aria-label="Refresh"
            title="Refresh"
            className="w-8 px-0"
          >
            <RefreshCw
              strokeWidth={1.5}
              className={cn(
                'w-4 h-4 text-[#6E6E73]',
                (loading || sessionLoading) && 'animate-spin text-[#111111]'
              )}
            />
          </Button>

          {/* Notifications */}
          <div className="relative" ref={notifRef}>
            <button
              type="button"
              onClick={() => {
                setNotifOpen((prev) => !prev);
                setProfileOpen(false);
              }}
              aria-label="Notifications"
              aria-expanded={notifOpen}
              className={cn(
                'relative w-8 h-8 rounded-lg flex items-center justify-center ui-interactive',
                notifOpen
                  ? 'bg-[#F7F7F8] text-[#111111]'
                  : 'text-[#6E6E73] hover:text-[#111111] hover:bg-[#F7F7F8]'
              )}
            >
              <Bell className="w-4 h-4" strokeWidth={1.5} />
              {notifications.length > 0 && (
                <span className="absolute top-1.5 right-1.5 w-1.5 h-1.5 rounded-full bg-[#111111]" />
              )}
            </button>

            {notifMounted && (
              <div
                className={cn(
                  'absolute right-0 mt-2 w-72 bg-white border border-[#E5E5E7] rounded-xl shadow-elevated overflow-hidden z-40 origin-top-right transition-[opacity,transform] ease-apple will-change-[transform,opacity]',
                  notifVisible
                    ? 'opacity-100 translate-y-0 scale-100 duration-200'
                    : 'opacity-0 -translate-y-1.5 scale-[0.98] duration-150 pointer-events-none'
                )}
              >
                <div className="px-4 py-2.5 border-b border-[#E5E5E7] flex items-center justify-between">
                  <span className="text-[12px] font-semibold text-[#111111]">Notifications</span>
                  <span className="text-[11px] text-[#6E6E73] tabular-nums">
                    {notifications.length}
                  </span>
                </div>
                {notifications.length === 0 ? (
                  <div className="p-5 text-center text-[12px] text-[#6E6E73]">
                    No pending items
                  </div>
                ) : (
                  <div className="divide-y divide-[#E5E5E7] max-h-72 overflow-y-auto">
                    {notifications.map((n) => (
                      <button
                        key={n.id}
                        type="button"
                        onClick={() => {
                          setActivePage(n.targetPage);
                          setNotifOpen(false);
                        }}
                        className="w-full text-left px-4 py-2.5 hover:bg-[#F7F7F8] transition-[background-color,transform] duration-150 ease-apple active:scale-[0.99] flex items-center gap-2.5 text-[12px] text-[#111111]"
                      >
                        <span
                          className={cn(
                            'w-1.5 h-1.5 rounded-full shrink-0',
                            n.isLive ? 'bg-[#16A34A]' : 'bg-[#111111]'
                          )}
                        />
                        <span className="truncate">{n.title}</span>
                      </button>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>

          {/* Teacher Profile */}
          <div className="relative" ref={profileRef}>
            <button
              type="button"
              onClick={() => {
                setProfileOpen((prev) => !prev);
                setNotifOpen(false);
              }}
              aria-expanded={profileOpen}
              className={cn(
                'h-8 px-2.5 rounded-lg border border-[#E5E5E7] bg-white hover:bg-[#F7F7F8] hover:border-[#C7C7CC] flex items-center gap-2 ui-interactive',
                profileOpen && 'border-[#111111] bg-[#F7F7F8]'
              )}
            >
              <User className="w-3.5 h-3.5 text-[#111111] shrink-0" strokeWidth={1.5} />
              <span className="hidden sm:inline text-[12px] font-medium text-[#111111] max-w-[100px] truncate">
                {teacherName || 'Teacher'}
              </span>
            </button>

            {profileMounted && (
              <div
                className={cn(
                  'absolute right-0 mt-2 w-64 bg-white border border-[#E5E5E7] rounded-xl shadow-elevated overflow-hidden z-40 origin-top-right transition-[opacity,transform] ease-apple will-change-[transform,opacity]',
                  profileVisible
                    ? 'opacity-100 translate-y-0 scale-100 duration-200'
                    : 'opacity-0 -translate-y-1.5 scale-[0.98] duration-150 pointer-events-none'
                )}
              >
                <div className="px-4 py-3 border-b border-[#E5E5E7]">
                  <div className="text-[13px] font-semibold text-[#111111] truncate">
                    {authUser ? authUser.full_name : teacherName || 'Teacher'}
                  </div>
                  <div className="text-[11px] text-[#6E6E73] truncate">
                    {authUser ? authUser.email : 'Local Reviewer'}
                  </div>
                </div>

                <div className="p-4 space-y-3">
                  <div>
                    <label className="block text-[11px] font-medium text-[#6E6E73] mb-1">
                      Reviewer Name
                    </label>
                    <input
                      type="text"
                      value={teacherName}
                      onChange={(e) => setTeacherName(e.target.value)}
                      placeholder="Teacher"
                      className="w-full h-8 px-2.5 text-[12px] bg-white text-[#111111] border border-[#E5E5E7] rounded-lg focus:outline-none focus:border-[#111111]"
                    />
                  </div>

                  <div className="pt-2 border-t border-[#E5E5E7]">
                    {authUser ? (
                      <Button
                        variant="secondary"
                        size="sm"
                        className="w-full"
                        icon={<LogOut className="w-3.5 h-3.5" strokeWidth={1.5} />}
                        onClick={() => {
                          signOut();
                          setProfileOpen(false);
                        }}
                      >
                        Sign Out
                      </Button>
                    ) : (
                      <Button
                        variant="primary"
                        size="sm"
                        className="w-full"
                        icon={<LogIn className="w-3.5 h-3.5" strokeWidth={1.5} />}
                        onClick={() => {
                          setAuthError(null);
                          setAuthMode('login');
                          setAuthModalOpen(true);
                          setProfileOpen(false);
                        }}
                      >
                        Sign In
                      </Button>
                    )}
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>
      </header>

      {/* Optional Non-Blocking Sign-In Modal */}
      <Modal
        open={authModalOpen}
        onClose={() => setAuthModalOpen(false)}
        title={authMode === 'login' ? 'Sign In' : 'Create Account'}
      >
        <form onSubmit={handleAuthSubmit} className="space-y-3.5 text-[13px]">
          {authError && (
            <div className="px-3 py-2 rounded-lg bg-[#F7F7F8] border border-[#E5E5E7] text-[12px] text-[#DC2626] animate-slide-down">
              {authError}
            </div>
          )}

          {authMode === 'register' && (
            <div>
              <label className="block text-[12px] font-medium text-[#111111] mb-1">Full Name</label>
              <input
                type="text"
                required
                value={authFullName}
                onChange={(e) => setAuthFullName(e.target.value)}
                placeholder="Dr. Ananya Verma"
                className="w-full h-9 px-3 bg-white border border-[#E5E5E7] rounded-lg focus:outline-none focus:border-[#111111]"
              />
            </div>
          )}

          <div>
            <label className="block text-[12px] font-medium text-[#111111] mb-1">Email</label>
            <input
              type="email"
              required
              value={authEmail}
              onChange={(e) => setAuthEmail(e.target.value)}
              placeholder="teacher@university.edu"
              className="w-full h-9 px-3 bg-white border border-[#E5E5E7] rounded-lg focus:outline-none focus:border-[#111111]"
            />
          </div>

          <div>
            <label className="block text-[12px] font-medium text-[#111111] mb-1">Password</label>
            <input
              type="password"
              required
              value={authPassword}
              onChange={(e) => setAuthPassword(e.target.value)}
              placeholder="••••••••"
              className="w-full h-9 px-3 bg-white border border-[#E5E5E7] rounded-lg focus:outline-none focus:border-[#111111]"
            />
          </div>

          <div className="flex items-center justify-between pt-2">
            <button
              type="button"
              onClick={() => {
                setAuthError(null);
                setAuthMode((m) => (m === 'login' ? 'register' : 'login'));
              }}
              className="text-[12px] text-[#6E6E73] hover:text-[#111111] underline transition-colors duration-150 ease-apple active:scale-[0.98]"
            >
              {authMode === 'login' ? 'Register instead' : 'Sign in instead'}
            </button>
            <div className="flex items-center gap-2">
              <Button variant="ghost" onClick={() => setAuthModalOpen(false)}>
                Cancel
              </Button>
              <Button type="submit" variant="primary" loading={authSubmitting}>
                {authMode === 'login' ? 'Sign In' : 'Create'}
              </Button>
            </div>
          </div>
        </form>
      </Modal>
    </>
  );
};
