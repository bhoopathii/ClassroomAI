import React from 'react';
import { cn } from './cn';

export interface StatTileProps {
  label: string;
  value: React.ReactNode;
  className?: string;
}

export const StatTile: React.FC<StatTileProps> = ({
  label,
  value,
  className,
}) => {
  return (
    <div
      className={cn(
        'bg-white border border-[#E5E5E7] rounded-xl px-5 py-4 flex flex-col justify-between gap-2 print-card',
        className
      )}
    >
      <span className="text-[12px] font-medium text-[#6E6E73] truncate">{label}</span>
      <div className="text-[28px] font-semibold tracking-[-0.03em] leading-none text-[#111111] tabular-nums">
        {value}
      </div>
    </div>
  );
};
