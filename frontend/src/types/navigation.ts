export type NavPageKey =
  | 'overview'
  | 'live'
  | 'students'
  | 'attendance'
  | 'seating'
  | 'observations'
  | 'analytics'
  | 'reports'
  | 'settings';

export interface NavItemConfig {
  key: NavPageKey;
  label: string;
}

export const NAV_ITEMS: NavItemConfig[] = [
  { key: 'overview', label: 'Overview' },
  { key: 'live', label: 'Live Monitoring' },
  { key: 'students', label: 'Students' },
  { key: 'attendance', label: 'Attendance' },
  { key: 'seating', label: 'Seating Arrangement' },
  { key: 'observations', label: 'Observations' },
  { key: 'analytics', label: 'Analytics' },
  { key: 'reports', label: 'Reports' },
  { key: 'settings', label: 'Settings' },
];
