import React from 'react';
import { Loader2 } from 'lucide-react';
import { cn } from './cn';

export type ButtonVariant = 'primary' | 'secondary' | 'ghost' | 'danger';
export type ButtonSize = 'xs' | 'sm' | 'md';

export interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: ButtonVariant;
  size?: ButtonSize;
  loading?: boolean;
  icon?: React.ReactNode;
}

const VARIANT_CLASSES: Record<ButtonVariant, string> = {
  primary:
    'bg-[#111111] text-white border border-transparent hover:bg-[#2B2B2B] active:bg-[#000000]',
  secondary:
    'bg-white text-[#111111] border border-[#E5E5E7] hover:bg-[#F7F7F8] active:bg-[#EFEFF1]',
  ghost:
    'bg-transparent text-[#6E6E73] border border-transparent hover:text-[#111111] hover:bg-[#F7F7F8]',
  danger:
    'bg-white text-[#DC2626] border border-[#E5E5E7] hover:bg-[#F7F7F8] active:bg-[#EFEFF1]',
};

const SIZE_CLASSES: Record<ButtonSize, string> = {
  xs: 'h-7 px-2.5 text-[12px] rounded-lg gap-1.5',
  sm: 'h-8 px-3.5 text-[13px] rounded-lg gap-1.5',
  md: 'h-9 px-4 text-[13px] rounded-lg gap-2',
};

export const Button: React.FC<ButtonProps> = ({
  variant = 'secondary',
  size = 'sm',
  loading = false,
  icon,
  disabled,
  className,
  children,
  type = 'button',
  ...props
}) => {
  return (
    <button
      type={type}
      disabled={disabled || loading}
      className={cn(
        'group inline-flex items-center justify-center font-medium transition-[transform,background-color,border-color,color,box-shadow,opacity] duration-150 ease-apple hover:scale-[1.012] active:scale-[0.975] active:duration-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#111111]/20 disabled:opacity-45 disabled:pointer-events-none disabled:hover:scale-100 whitespace-nowrap',
        VARIANT_CLASSES[variant],
        SIZE_CLASSES[size],
        className
      )}
      {...props}
    >
      {loading ? (
        <Loader2 className="w-3.5 h-3.5 animate-spin shrink-0" strokeWidth={1.5} />
      ) : icon ? (
        <span className="shrink-0 inline-flex items-center transition-transform duration-150 ease-apple group-hover:scale-105 group-active:scale-95">
          {icon}
        </span>
      ) : null}
      {children && <span>{children}</span>}
    </button>
  );
};
