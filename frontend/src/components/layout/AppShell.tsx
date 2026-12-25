import React, { useState } from 'react';
import { X } from 'lucide-react';
import { useClassroomSession } from '../../context/ClassroomContext';
import { Select } from '../ui';
import { Sidebar } from './Sidebar';
import { TopBar } from './TopBar';

interface AppShellProps {
  children: React.ReactNode;
}

export const AppShell: React.FC<AppShellProps> = ({ children }) => {
  const {
    error,
    clearError,
    classrooms,
    selectedClassroomId,
    setSelectedClassroomId,
  } = useClassroomSession();

  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  return (
    <div className="min-h-screen bg-[#FFFFFF] text-[#111111] flex">
      <Sidebar
        collapsed={sidebarCollapsed}
        onToggleCollapse={() => setSidebarCollapsed((prev) => !prev)}
        mobileOpen={mobileMenuOpen}
        onCloseMobile={() => setMobileMenuOpen(false)}
      />

      <div className="flex-1 min-w-0 flex flex-col">
        <TopBar onOpenMobileMenu={() => setMobileMenuOpen(true)} />

        <main className="flex-1 w-full max-w-[1440px] mx-auto px-4 sm:px-6 lg:px-8 py-6 space-y-5 print-only-full">
          {/* Mobile classroom selector */}
          <div className="sm:hidden no-print">
            <Select
              aria-label="Classroom"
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

          {/* Clean single-line error/status bar */}
          {error && (
            <div className="bg-[#F7F7F8] border border-[#E5E5E7] text-[#111111] rounded-xl px-4 py-2.5 text-[13px] flex items-center justify-between gap-3 no-print animate-slide-down">
              <div className="flex items-center gap-2.5 min-w-0">
                <span className="w-1.5 h-1.5 rounded-full bg-[#DC2626] shrink-0" />
                <span className="truncate">{error}</span>
              </div>
              <button
                type="button"
                onClick={clearError}
                aria-label="Dismiss status"
                className="p-1 rounded-md text-[#6E6E73] hover:text-[#111111] hover:bg-[#E5E5E7]/60 shrink-0 ui-interactive"
              >
                <X className="w-3.5 h-3.5" strokeWidth={1.5} />
              </button>
            </div>
          )}

          {children}
        </main>
      </div>
    </div>
  );
};
