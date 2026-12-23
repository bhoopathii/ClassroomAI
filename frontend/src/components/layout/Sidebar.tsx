import React from 'react';
import {
  Activity,
  BarChart3,
  CheckCircle2,
  FileText,
  LayoutDashboard,
  LayoutGrid,
  PanelLeftClose,
  PanelLeftOpen,
  Settings,
  Users,
  Video,
  X,
  type LucideIcon,
} from 'lucide-react';
import { useClassroomSession } from '../../context/ClassroomContext';
import { NAV_ITEMS, NavPageKey } from '../../types/navigation';
import { cn, Tooltip } from '../ui';

const NAV_ICONS: Record<NavPageKey, LucideIcon> = {
  overview: LayoutDashboard,
  live: Video,
  students: Users,
  attendance: CheckCircle2,
  seating: LayoutGrid,
  observations: Activity,
  analytics: BarChart3,
  reports: FileText,
  settings: Settings,
};

interface SidebarProps {
  collapsed: boolean;
  onToggleCollapse: () => void;
  mobileOpen: boolean;
  onCloseMobile: () => void;
}

export const Sidebar: React.FC<SidebarProps> = ({
  collapsed,
  onToggleCollapse,
  mobileOpen,
  onCloseMobile,
}) => {
  const { activePage, setActivePage, liveCamStatus, selectedSession } = useClassroomSession();

  const handleSelect = (key: NavPageKey) => {
    setActivePage(key);
    onCloseMobile();
  };

  const renderNavList = (isCollapsed: boolean) => (
    <nav className="flex-1 px-2.5 py-3 space-y-1 overflow-y-auto" aria-label="Primary Navigation">
      {NAV_ITEMS.map((item) => {
        const Icon = NAV_ICONS[item.key];
        const isActive = activePage === item.key;
        const showLiveDot =
          item.key === 'live' && (liveCamStatus === 'active' || selectedSession?.status === 'ACTIVE');

        const btn = (
          <button
            key={item.key}
            type="button"
            onClick={() => handleSelect(item.key)}
            aria-current={isActive ? 'page' : undefined}
            className={cn(
              'w-full flex items-center gap-3 px-3 h-9 rounded-lg text-[13px] transition-all duration-150 ease-out relative',
              isActive
                ? 'bg-[#F7F7F8] text-[#111111] font-medium'
                : 'text-[#6E6E73] hover:text-[#111111] hover:bg-[#F7F7F8]/70',
              isCollapsed && 'justify-center px-0'
            )}
          >
            <Icon
              strokeWidth={1.5}
              className={cn(
                'w-4 h-4 shrink-0 transition-colors',
                isActive ? 'text-[#111111]' : 'text-[#6E6E73]'
              )}
            />
            {!isCollapsed && <span className="truncate flex-1 text-left">{item.label}</span>}
            {showLiveDot && (
              <span
                className={cn(
                  'w-1.5 h-1.5 rounded-full bg-[#16A34A] shrink-0',
                  liveCamStatus === 'active' && 'animate-pulse',
                  isCollapsed && 'absolute top-2 right-2'
                )}
              />
            )}
          </button>
        );

        if (isCollapsed) {
          return (
            <Tooltip key={item.key} content={item.label} side="right">
              <div className="w-full">{btn}</div>
            </Tooltip>
          );
        }

        return btn;
      })}
    </nav>
  );

  return (
    <>
      {/* Desktop Collapsible Sidebar */}
      <aside
        className={cn(
          'hidden md:flex flex-col shrink-0 bg-white border-r border-[#E5E5E7] h-screen sticky top-0 transition-[width] duration-150 ease-out no-print z-30',
          collapsed ? 'w-[68px]' : 'w-[232px]'
        )}
      >
        <div
          className={cn(
            'h-14 border-b border-[#E5E5E7] flex items-center shrink-0',
            collapsed ? 'justify-center px-2' : 'justify-between px-4'
          )}
        >
          {!collapsed && (
            <span className="text-[15px] font-semibold tracking-[-0.02em] text-[#111111] truncate">
              ClassroomAI
            </span>
          )}

          <button
            type="button"
            onClick={onToggleCollapse}
            title={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            className="p-1.5 rounded-lg text-[#6E6E73] hover:text-[#111111] hover:bg-[#F7F7F8] transition-colors"
          >
            {collapsed ? (
              <PanelLeftOpen className="w-4 h-4" strokeWidth={1.5} />
            ) : (
              <PanelLeftClose className="w-4 h-4" strokeWidth={1.5} />
            )}
          </button>
        </div>

        {renderNavList(collapsed)}
      </aside>

      {/* Mobile Slide-Over Sidebar Drawer */}
      {mobileOpen && (
        <div
          className="fixed inset-0 z-50 bg-[#111111]/25 md:hidden flex no-print"
          onMouseDown={(e) => {
            if (e.target === e.currentTarget) onCloseMobile();
          }}
        >
          <aside className="w-[248px] max-w-[82vw] h-full bg-white border-r border-[#E5E5E7] shadow-elevated flex flex-col">
            <div className="h-14 px-4 border-b border-[#E5E5E7] flex items-center justify-between shrink-0">
              <span className="text-[15px] font-semibold tracking-[-0.02em] text-[#111111]">
                ClassroomAI
              </span>
              <button
                type="button"
                onClick={onCloseMobile}
                aria-label="Close navigation menu"
                className="p-1.5 rounded-lg text-[#6E6E73] hover:text-[#111111] hover:bg-[#F7F7F8]"
              >
                <X className="w-4 h-4" strokeWidth={1.5} />
              </button>
            </div>
            {renderNavList(false)}
          </aside>
        </div>
      )}
    </>
  );
};
