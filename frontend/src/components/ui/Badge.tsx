import React from 'react';
import { cn } from './cn';

export type BadgeTone = 'neutral' | 'info' | 'success' | 'warning' | 'error';

export interface BadgeProps extends React.HTMLAttributes<HTMLSpanElement> {
  tone?: BadgeTone;
  dot?: boolean;
  pulse?: boolean;
}

const DOT_CLASSES: Record<BadgeTone, string> = {
  neutral: 'bg-[#6E6E73]',
  info: 'bg-[#111111]',
  success: 'bg-[#16A34A]',
  warning: 'bg-[#6E6E73]',
  error: 'bg-[#DC2626]',
};

export const Badge: React.FC<BadgeProps> = ({
  tone = 'neutral',
  dot = true,
  pulse = false,
  className,
  children,
  ...props
}) => {
  return (
    <span
      className={cn(
        'inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-md border border-[#E5E5E7] bg-[#F7F7F8] text-[#111111] text-[12px] font-medium leading-5 whitespace-nowrap',
        className
      )}
      {...props}
    >
      {dot && (
        <span
          className={cn(
            'w-1.5 h-1.5 rounded-full shrink-0',
            DOT_CLASSES[tone],
            pulse && 'animate-pulse'
          )}
        />
      )}
      <span>{children}</span>
    </span>
  );
};
