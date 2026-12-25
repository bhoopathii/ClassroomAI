import React, { useEffect, useState } from 'react';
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
  const [mobileMounted, setMobileMounted] = useState(mobileOpen);
  const [mobileVisible, setMobileVisible] = useState(false);

  useEffect(() => {
    if (mobileOpen) {
      setMobileMounted(true);
      let raf1 = 0;
      let raf2 = 0;
      raf1 = requestAnimationFrame(() => {
        raf2 = requestAnimationFrame(() => setMobileVisible(true));
      });
      return () => {
        cancelAnimationFrame(raf1);
        cancelAnimationFrame(raf2);
      };
    }
    setMobileVisible(false);
    const timer = window.setTimeout(() => setMobileMounted(false), 240);
    return () => window.clearTimeout(timer);
  }, [mobileOpen]);

  const handleSelect = (key: NavPageKey) => {
    setActivePage(key);
    onCloseMobile();
  };

  const renderNavList = (isCollapsed: boolean) => (
    <nav
      className="flex-1 flex flex-col gap-1 px-3 py-3 overflow-y-auto overflow-x-hidden"
      aria-label="Primary Navigation"
    >
      {NAV_ITEMS.map((item) => {
        const Icon = NAV_ICONS[item.key];
        const isActive = activePage === item.key;
        const showLiveDot =
          item.key === 'live' && (liveCamStatus === 'active' || selectedSession?.status === 'ACTIVE');

        return (
          <Tooltip
            key={item.key}
            content={item.label}
            side="right"
            disabled={!isCollapsed}
            fullWidth
            offset={16}
          >
            <button
              type="button"
              onClick={() => handleSelect(item.key)}
              aria-current={isActive ? 'page' : undefined}
              aria-label={isCollapsed ? item.label : undefined}
              className={cn(
                'group w-full flex items-center px-3 h-9 rounded-lg text-[13px] transition-[background-color,color,transform] duration-150 ease-apple active:scale-[0.98] relative overflow-hidden',
                isActive
                  ? 'bg-[#F7F7F8] text-[#111111] font-medium'
                  : 'text-[#6E6E73] hover:text-[#111111] hover:bg-[#F7F7F8]/70'
              )}
            >
              <Icon
                strokeWidth={1.5}
                className={cn(
                  'w-4 h-4 shrink-0 transition-[color,transform] duration-150 ease-apple group-hover:scale-105 group-active:scale-95',
                  isActive ? 'text-[#111111]' : 'text-[#6E6E73] group-hover:text-[#111111]'
                )}
              />
              <span
                className={cn(
                  'truncate text-left whitespace-nowrap transition-[opacity,max-width,margin] duration-200 ease-out',
                  isCollapsed
                    ? 'max-w-0 ml-0 opacity-0 pointer-events-none'
                    : 'flex-1 max-w-[160px] ml-3 opacity-100'
                )}
              >
                {item.label}
              </span>
              {showLiveDot && (
                <span
                  className={cn(
                    'w-1.5 h-1.5 rounded-full bg-[#16A34A] shrink-0 transition-all duration-150',
                    liveCamStatus === 'active' && 'animate-pulse',
                    isCollapsed && 'absolute top-2 right-2'
                  )}
                />
              )}
            </button>
          </Tooltip>
        );
      })}
    </nav>
  );

  return (
    <>
      {/* Desktop Collapsible Sidebar */}
      <aside
        className={cn(
          'hidden md:flex flex-col shrink-0 bg-white border-r border-[#E5E5E7] h-screen sticky top-0 transition-[width] duration-200 ease-out no-print z-30 overflow-hidden',
          collapsed ? 'w-[65px]' : 'w-[232px]'
        )}
      >
        <div className="h-14 border-b border-[#E5E5E7] px-3 flex items-center justify-between shrink-0 overflow-hidden">
          <span
            className={cn(
              'text-[15px] font-semibold tracking-[-0.02em] text-[#111111] truncate whitespace-nowrap transition-[opacity,max-width,padding] duration-200 ease-out',
              collapsed ? 'max-w-0 pl-0 opacity-0 pointer-events-none' : 'max-w-[150px] pl-1.5 opacity-100'
            )}
          >
            ClassroomAI
          </span>

          <button
            type="button"
            onClick={onToggleCollapse}
            title={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            className="w-10 h-9 flex items-center justify-center rounded-lg text-[#6E6E73] hover:text-[#111111] hover:bg-[#F7F7F8] ui-interactive shrink-0"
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
      {mobileMounted && (
        <div
          className={cn(
            'fixed inset-0 z-50 bg-[#111111]/25 md:hidden flex no-print transition-opacity duration-200 ease-apple',
            mobileVisible ? 'opacity-100' : 'opacity-0 pointer-events-none'
          )}
          onMouseDown={(e) => {
            if (e.target === e.currentTarget) onCloseMobile();
          }}
        >
          <aside
            className={cn(
              'w-[248px] max-w-[82vw] h-full bg-white border-r border-[#E5E5E7] shadow-elevated flex flex-col transition-transform duration-240 ease-apple will-change-transform',
              mobileVisible ? 'translate-x-0' : '-translate-x-full'
            )}
          >
            <div className="h-14 px-4 border-b border-[#E5E5E7] flex items-center justify-between shrink-0">
              <span className="text-[15px] font-semibold tracking-[-0.02em] text-[#111111]">
                ClassroomAI
              </span>
              <button
                type="button"
                onClick={onCloseMobile}
                aria-label="Close navigation menu"
                className="p-1.5 rounded-lg text-[#6E6E73] hover:text-[#111111] hover:bg-[#F7F7F8] ui-interactive"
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
