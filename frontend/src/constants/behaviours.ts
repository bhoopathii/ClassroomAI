export type BehaviourClassKey =
  | 'facing_teaching_area'
  | 'writing'
  | 'raising_hand'
  | 'using_mobile_phone'
  | 'head_down_posture'
  | 'looking_away'
  | 'head_resting_on_hand'
  | 'other_or_unknown';

export interface BehaviourMeta {
  key: BehaviourClassKey;
  label: string;
  shortLabel: string;
  barColor: string;
  dotColor: string;
}

export const BEHAVIOUR_CLASSES: BehaviourMeta[] = [
  {
    key: 'facing_teaching_area',
    label: 'Facing Front',
    shortLabel: 'Facing Front',
    barColor: '#111111',
    dotColor: '#111111',
  },
  {
    key: 'writing',
    label: 'Writing',
    shortLabel: 'Writing',
    barColor: '#3F3F46',
    dotColor: '#3F3F46',
  },
  {
    key: 'raising_hand',
    label: 'Raising Hand',
    shortLabel: 'Raising Hand',
    barColor: '#52525B',
    dotColor: '#52525B',
  },
  {
    key: 'using_mobile_phone',
    label: 'Mobile Phone',
    shortLabel: 'Mobile Phone',
    barColor: '#6E6E73',
    dotColor: '#6E6E73',
  },
  {
    key: 'head_down_posture',
    label: 'Head Down',
    shortLabel: 'Head Down',
    barColor: '#8E8E93',
    dotColor: '#8E8E93',
  },
  {
    key: 'looking_away',
    label: 'Looking Away',
    shortLabel: 'Looking Away',
    barColor: '#A1A1AA',
    dotColor: '#A1A1AA',
  },
  {
    key: 'head_resting_on_hand',
    label: 'Hand on Face',
    shortLabel: 'Hand on Face',
    barColor: '#B4B4BC',
    dotColor: '#B4B4BC',
  },
  {
    key: 'other_or_unknown',
    label: 'Other / Unobservable',
    shortLabel: 'Other',
    barColor: '#D4D4D8',
    dotColor: '#D4D4D8',
  },
];

export const BEHAVIOUR_META_MAP: Record<string, BehaviourMeta> = Object.fromEntries(
  BEHAVIOUR_CLASSES.map((item) => [item.key, item])
);

export function getBehaviourMeta(key: string): BehaviourMeta {
  return (
    BEHAVIOUR_META_MAP[key] || {
      key: 'other_or_unknown',
      label: key.replace(/_/g, ' '),
      shortLabel: key.replace(/_/g, ' '),
      barColor: '#A1A1AA',
      dotColor: '#A1A1AA',
    }
  );
}

export const ATTENDANCE_THRESHOLD_PERCENT = 75;

export const ETHICAL_NOTICE_TEXT =
  'Observations are experimental physical posture estimates kept strictly separate from 75% attendance.';
