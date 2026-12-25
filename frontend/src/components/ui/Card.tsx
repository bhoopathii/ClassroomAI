import React from 'react';
import { cn } from './cn';

export interface CardProps extends React.HTMLAttributes<HTMLDivElement> {
  padding?: 'none' | 'sm' | 'md' | 'lg';
  interactive?: boolean;
}

export const Card: React.FC<CardProps> = ({
  className,
  padding = 'none',
  interactive = false,
  children,
  ...props
}) => {
  const paddingCls =
    padding === 'sm'
      ? 'p-4'
      : padding === 'md'
        ? 'p-5'
        : padding === 'lg'
          ? 'p-6'
          : '';

  return (
    <div
      className={cn(
        'bg-white border border-[#E5E5E7] rounded-xl print-card',
        interactive && 'ui-interactive-card',
        paddingCls,
        className
      )}
      {...props}
    >
      {children}
    </div>
  );
};

export interface CardHeaderProps
  extends Omit<React.HTMLAttributes<HTMLDivElement>, 'title'> {
  title: React.ReactNode;
  subtitle?: React.ReactNode;
  action?: React.ReactNode;
}

export const CardHeader: React.FC<CardHeaderProps> = ({
  title,
  subtitle,
  action,
  className,
  ...props
}) => (
  <div
    className={cn(
      'px-5 py-3.5 border-b border-[#E5E5E7] flex flex-wrap items-center justify-between gap-3',
      className
    )}
    {...props}
  >
    <div className="min-w-0">
      <h2 className="text-[14px] font-semibold tracking-[-0.01em] text-[#111111] truncate">
        {title}
      </h2>
      {subtitle && (
        <p className="text-[12px] text-[#6E6E73] mt-0.5 truncate">{subtitle}</p>
      )}
    </div>
    {action && <div className="flex items-center gap-2 shrink-0">{action}</div>}
  </div>
);

export const CardFooter: React.FC<React.HTMLAttributes<HTMLDivElement>> = ({
  className,
  children,
  ...props
}) => (
  <div
    className={cn(
      'px-5 py-3.5 bg-[#F7F7F8] border-t border-[#E5E5E7] rounded-b-xl flex items-center justify-between gap-3',
      className
    )}
    {...props}
  >
    {children}
  </div>
);
