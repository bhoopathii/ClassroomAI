import React from 'react';
import { cn } from './cn';

export interface TooltipProps {
  content: string;
  children: React.ReactNode;
  side?: 'right' | 'top' | 'bottom';
  disabled?: boolean;
}

export const Tooltip: React.FC<TooltipProps> = ({
  content,
  children,
  side = 'right',
  disabled = false,
}) => {
  if (disabled) return <>{children}</>;

  const posCls =
    side === 'right'
      ? 'left-full top-1/2 -translate-y-1/2 ml-2'
      : side === 'top'
        ? 'bottom-full left-1/2 -translate-x-1/2 mb-1.5'
        : 'top-full left-1/2 -translate-x-1/2 mt-1.5';

  return (
    <div className="relative group inline-flex items-center">
      {children}
      <div
        role="tooltip"
        className={cn(
          'pointer-events-none opacity-0 group-hover:opacity-100 transition-opacity duration-150 absolute z-50 px-2.5 py-1 rounded-md bg-[#111111] text-white text-[11px] font-medium whitespace-nowrap shadow-elevated',
          posCls
        )}
      >
        {content}
      </div>
    </div>
  );
};
