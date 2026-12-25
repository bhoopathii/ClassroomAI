import React, { useEffect, useRef, useState } from 'react';
import { cn } from './cn';

export interface TooltipProps {
  content: string;
  children: React.ReactNode;
  side?: 'right' | 'top' | 'bottom';
  disabled?: boolean;
  fullWidth?: boolean;
  offset?: number;
  className?: string;
}

export const Tooltip: React.FC<TooltipProps> = ({
  content,
  children,
  side = 'right',
  disabled = false,
  fullWidth = false,
  offset = 8,
  className,
}) => {
  const triggerRef = useRef<HTMLDivElement | null>(null);
  const [open, setOpen] = useState(false);
  const [coords, setCoords] = useState<{ top: number; left: number }>({ top: 0, left: 0 });

  useEffect(() => {
    if (disabled) setOpen(false);
  }, [disabled]);

  const showTooltip = () => {
    if (disabled || !triggerRef.current) return;
    const rect = triggerRef.current.getBoundingClientRect();
    if (side === 'right') {
      setCoords({ top: rect.top + rect.height / 2, left: rect.right + offset });
    } else if (side === 'top') {
      setCoords({ top: rect.top - offset, left: rect.left + rect.width / 2 });
    } else {
      setCoords({ top: rect.bottom + offset, left: rect.left + rect.width / 2 });
    }
    setOpen(true);
  };

  if (disabled && !fullWidth) return <>{children}</>;

  const transformStyle =
    side === 'right'
      ? 'translateY(-50%)'
      : side === 'top'
        ? 'translate(-50%, -100%)'
        : 'translate(-50%, 0)';

  return (
    <div
      ref={triggerRef}
      onMouseEnter={showTooltip}
      onMouseLeave={() => setOpen(false)}
      onFocus={showTooltip}
      onBlur={() => setOpen(false)}
      className={cn(
        'relative items-center',
        fullWidth ? 'flex w-full' : 'inline-flex',
        className
      )}
    >
      {children}
      {!disabled && (
        <div
          role="tooltip"
          style={{
            position: 'fixed',
            top: `${coords.top}px`,
            left: `${coords.left}px`,
            transform: transformStyle,
          }}
          className={cn(
            'pointer-events-none transition-opacity duration-150 z-50 px-2.5 py-1 rounded-md bg-[#111111] text-white text-[11px] font-medium whitespace-nowrap shadow-elevated',
            open ? 'opacity-100' : 'opacity-0'
          )}
        >
          {content}
        </div>
      )}
    </div>
  );
};
