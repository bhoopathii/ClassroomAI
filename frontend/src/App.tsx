import React, { lazy, Suspense } from 'react';
import { ClassroomProvider, useClassroomSession } from './context/ClassroomContext';
import { AppShell } from './components/layout/AppShell';
import { ManualOverrideModal } from './components/attendance/ManualOverrideModal';
import { Skeleton } from './components/ui';

const OverviewPage = lazy(() =>
  import('./pages/OverviewPage').then((m) => ({ default: m.OverviewPage }))
);
const LiveMonitoringPage = lazy(() =>
  import('./pages/LiveMonitoringPage').then((m) => ({ default: m.LiveMonitoringPage }))
);
const StudentsPage = lazy(() =>
  import('./pages/StudentsPage').then((m) => ({ default: m.StudentsPage }))
);
const AttendancePage = lazy(() =>
  import('./pages/AttendancePage').then((m) => ({ default: m.AttendancePage }))
);
const SeatingPage = lazy(() =>
  import('./pages/SeatingPage').then((m) => ({ default: m.SeatingPage }))
);
const ObservationsPage = lazy(() =>
  import('./pages/ObservationsPage').then((m) => ({ default: m.ObservationsPage }))
);
const AnalyticsPage = lazy(() =>
  import('./pages/AnalyticsPage').then((m) => ({ default: m.AnalyticsPage }))
);
const ReportsPage = lazy(() =>
  import('./pages/ReportsPage').then((m) => ({ default: m.ReportsPage }))
);
const SettingsPage = lazy(() =>
  import('./pages/SettingsPage').then((m) => ({ default: m.SettingsPage }))
);

const PageFallback: React.FC = () => (
  <div className="space-y-4 animate-fade-in">
    <Skeleton className="h-24 w-full" rounded="xl" />
    <Skeleton className="h-80 w-full" rounded="xl" />
  </div>
);

const PageRouter: React.FC = () => {
  const { activePage } = useClassroomSession();

  return (
    <Suspense fallback={<PageFallback />}>
      <div key={activePage} className="animate-page-enter">
        {activePage === 'overview' && <OverviewPage />}
        {activePage === 'live' && <LiveMonitoringPage />}
        {activePage === 'students' && <StudentsPage />}
        {activePage === 'attendance' && <AttendancePage />}
        {activePage === 'seating' && <SeatingPage />}
        {activePage === 'observations' && <ObservationsPage />}
        {activePage === 'analytics' && <AnalyticsPage />}
        {activePage === 'reports' && <ReportsPage />}
        {activePage === 'settings' && <SettingsPage />}
      </div>
    </Suspense>
  );
};

export default function App() {
  return (
    <ClassroomProvider>
      <AppShell>
        <PageRouter />
      </AppShell>
      <ManualOverrideModal />
    </ClassroomProvider>
  );
}
