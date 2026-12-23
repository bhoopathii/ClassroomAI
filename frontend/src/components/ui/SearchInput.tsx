import React from 'react';
import { Search, X } from 'lucide-react';
import { cn } from './cn';

export interface SearchInputProps
  extends Omit<React.InputHTMLAttributes<HTMLInputElement>, 'onChange'> {
  value: string;
  onChange: (value: string) => void;
  containerClassName?: string;
}

export const SearchInput: React.FC<SearchInputProps> = ({
  value,
  onChange,
  placeholder = 'Search...',
  containerClassName,
  className,
  ...props
}) => {
  return (
    <div className={cn('relative flex items-center', containerClassName)}>
      <Search className="w-3.5 h-3.5 text-[#6E6E73] absolute left-3 pointer-events-none" strokeWidth={1.5} />
      <input
        type="text"
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder={placeholder}
        className={cn(
          'w-full h-8 pl-8 pr-7 text-[13px] bg-white text-[#111111] placeholder:text-[#6E6E73] border border-[#E5E5E7] rounded-lg transition-all duration-150 ease-out focus:outline-none focus:border-[#111111] focus:ring-2 focus:ring-[#111111]/10',
          className
        )}
        {...props}
      />
      {value && (
        <button
          type="button"
          onClick={() => onChange('')}
          aria-label="Clear search"
          className="absolute right-2 text-[#6E6E73] hover:text-[#111111] p-0.5 rounded"
        >
          <X className="w-3.5 h-3.5" strokeWidth={1.5} />
        </button>
      )}
    </div>
  );
};
