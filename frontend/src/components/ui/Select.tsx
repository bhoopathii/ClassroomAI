import React from 'react';
import { ChevronDown } from 'lucide-react';
import { cn } from './cn';

export interface SelectOption {
  value: string;
  label: string;
  disabled?: boolean;
}

export interface SelectProps
  extends Omit<React.SelectHTMLAttributes<HTMLSelectElement>, 'children'> {
  options?: SelectOption[];
  children?: React.ReactNode;
  containerClassName?: string;
}

export const Select: React.FC<SelectProps> = ({
  options,
  children,
  containerClassName,
  className,
  ...props
}) => {
  return (
    <div className={cn('relative inline-flex items-center', containerClassName)}>
      <select
        className={cn(
          'w-full h-8 appearance-none bg-white text-[#111111] text-[13px] font-medium pl-3 pr-8 border border-[#E5E5E7] rounded-lg transition-all duration-150 ease-out focus:outline-none focus:border-[#111111] focus:ring-2 focus:ring-[#111111]/10 disabled:opacity-50 disabled:bg-[#F7F7F8]',
          className
        )}
        {...props}
      >
        {options
          ? options.map((opt) => (
              <option key={opt.value} value={opt.value} disabled={opt.disabled}>
                {opt.label}
              </option>
            ))
          : children}
      </select>
      <ChevronDown className="w-3.5 h-3.5 text-[#6E6E73] absolute right-2.5 pointer-events-none" strokeWidth={1.5} />
    </div>
  );
};
