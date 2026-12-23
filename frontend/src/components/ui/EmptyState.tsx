import React from 'react';
import { cn } from './cn';

export interface EmptyStateProps {
  icon?: React.ReactNode;
  title: string;
  description?: string;
  action?: React.ReactNode;
  className?: string;
  compact?: boolean;
}

export const EmptyState: React.FC<EmptyStateProps> = ({
  icon,
  title,
  description,
  action,
  className,
  compact = false,
}) => {
  return (
    <div
      className={cn(
        'flex flex-col items-center justify-center text-center',
        compact ? 'py-7 px-4' : 'py-10 px-6',
        className
      )}
    >
      {icon && (
        <div className="w-9 h-9 rounded-lg bg-[#F7F7F8] border border-[#E5E5E7] flex items-center justify-center text-[#6E6E73] mb-2.5">
          {icon}
        </div>
      )}
      <p className="text-[13px] font-medium text-[#111111]">{title}</p>
      {description && (
        <p className="text-[12px] text-[#6E6E73] mt-1 max-w-sm leading-snug">
          {description}
        </p>
      )}
      {action && <div className="mt-3.5">{action}</div>}
    </div>
  );
};
