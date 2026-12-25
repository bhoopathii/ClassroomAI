import React, { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { Check, ChevronDown } from 'lucide-react';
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

function getNodeText(node: React.ReactNode): string {
  if (node == null || typeof node === 'boolean') return '';
  if (typeof node === 'string' || typeof node === 'number') return String(node);
  if (Array.isArray(node)) return node.map(getNodeText).join('');
  if (React.isValidElement(node)) {
    return getNodeText((node.props as { children?: React.ReactNode }).children);
  }
  return '';
}

function extractOptionsFromChildren(children: React.ReactNode): SelectOption[] {
  const result: SelectOption[] = [];
  React.Children.forEach(children, (child) => {
    if (!React.isValidElement(child)) return;
    if (child.type === React.Fragment) {
      result.push(
        ...extractOptionsFromChildren((child.props as { children?: React.ReactNode }).children)
      );
      return;
    }
    if (child.type === 'option') {
      const props = child.props as {
        value?: string | number;
        disabled?: boolean;
        children?: React.ReactNode;
      };
      const label = getNodeText(props.children).trim();
      const value = props.value !== undefined ? String(props.value) : label;
      result.push({
        value,
        label: label || value,
        disabled: Boolean(props.disabled),
      });
    }
  });
  return result;
}

export const Select: React.FC<SelectProps> = ({
  options,
  children,
  containerClassName,
  className,
  value,
  defaultValue,
  onChange,
  disabled,
  name,
  id,
  'aria-label': ariaLabel,
  title,
  onBlur,
  onFocus,
}) => {
  const resolvedOptions = useMemo(
    () => (options ? options : extractOptionsFromChildren(children)),
    [options, children]
  );

  const isControlled = value !== undefined;
  const [uncontrolledValue, setUncontrolledValue] = useState<string>(() => {
    if (defaultValue !== undefined) return String(defaultValue);
    return resolvedOptions[0]?.value ?? '';
  });

  const currentValue = isControlled ? String(value ?? '') : uncontrolledValue;

  const selectedOption = useMemo(
    () => resolvedOptions.find((opt) => opt.value === currentValue) ?? resolvedOptions[0] ?? null,
    [resolvedOptions, currentValue]
  );

  const longestLabel = useMemo(
    () =>
      resolvedOptions.reduce(
        (longest, opt) => (opt.label.length > longest.length ? opt.label : longest),
        ''
      ),
    [resolvedOptions]
  );

  const [open, setOpen] = useState(false);
  const [mounted, setMounted] = useState(false);
  const [visible, setVisible] = useState(false);
  const [highlightedIndex, setHighlightedIndex] = useState<number>(-1);
  const [menuStyle, setMenuStyle] = useState<{
    top: number;
    left: number;
    width: number;
    openUpward: boolean;
  } | null>(null);

  const triggerRef = useRef<HTMLButtonElement>(null);
  const menuRef = useRef<HTMLDivElement>(null);

  const updatePosition = useCallback(() => {
    const trigger = triggerRef.current;
    if (!trigger) return;
    const rect = trigger.getBoundingClientRect();
    const estimatedMaxHeight = 256;
    const spaceBelow = window.innerHeight - rect.bottom;
    const spaceAbove = rect.top;
    const openUpward = spaceBelow < 180 && spaceAbove > spaceBelow;
    const width = Math.min(Math.max(rect.width, 180), window.innerWidth - 24);
    const maxLeft = Math.max(12, window.innerWidth - width - 12);
    const left = Math.min(Math.max(12, rect.left), maxLeft);
    const top = openUpward
      ? Math.max(12, rect.top - 6)
      : Math.min(window.innerHeight - estimatedMaxHeight * 0.25, rect.bottom + 6);

    setMenuStyle({ top, left, width, openUpward });
  }, []);

  useEffect(() => {
    if (open) {
      setMounted(true);
      updatePosition();
      const idx = resolvedOptions.findIndex((o) => o.value === currentValue && !o.disabled);
      setHighlightedIndex(idx >= 0 ? idx : resolvedOptions.findIndex((o) => !o.disabled));
      let raf1 = 0;
      let raf2 = 0;
      raf1 = requestAnimationFrame(() => {
        raf2 = requestAnimationFrame(() => setVisible(true));
      });
      return () => {
        cancelAnimationFrame(raf1);
        cancelAnimationFrame(raf2);
      };
    }
    setVisible(false);
    const timer = window.setTimeout(() => setMounted(false), 160);
    return () => window.clearTimeout(timer);
  }, [open, updatePosition, resolvedOptions, currentValue]);

  useLayoutEffect(() => {
    if (!open) return;
    updatePosition();
    const handleReposition = () => updatePosition();
    window.addEventListener('resize', handleReposition);
    window.addEventListener('scroll', handleReposition, true);
    return () => {
      window.removeEventListener('resize', handleReposition);
      window.removeEventListener('scroll', handleReposition, true);
    };
  }, [open, updatePosition]);

  useEffect(() => {
    if (!open) return;
    const handleOutside = (e: MouseEvent) => {
      const target = e.target as Node;
      if (triggerRef.current?.contains(target)) return;
      if (menuRef.current?.contains(target)) return;
      setOpen(false);
    };
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        setOpen(false);
        triggerRef.current?.focus();
      }
    };
    document.addEventListener('mousedown', handleOutside);
    window.addEventListener('keydown', handleKeyDown);
    return () => {
      document.removeEventListener('mousedown', handleOutside);
      window.removeEventListener('keydown', handleKeyDown);
    };
  }, [open]);

  const commitSelection = useCallback(
    (option: SelectOption) => {
      if (option.disabled || disabled) return;
      if (!isControlled) {
        setUncontrolledValue(option.value);
      }
      if (onChange && option.value !== currentValue) {
        const syntheticEvent = {
          target: { value: option.value, name: name ?? '' },
          currentTarget: { value: option.value, name: name ?? '' },
        } as unknown as React.ChangeEvent<HTMLSelectElement>;
        onChange(syntheticEvent);
      }
      setOpen(false);
      triggerRef.current?.focus();
    },
    [disabled, isControlled, onChange, currentValue, name]
  );

  const moveHighlight = useCallback(
    (direction: 1 | -1) => {
      if (resolvedOptions.length === 0) return;
      let next = highlightedIndex;
      for (let step = 0; step < resolvedOptions.length; step++) {
        next = (next + direction + resolvedOptions.length) % resolvedOptions.length;
        if (!resolvedOptions[next].disabled) {
          setHighlightedIndex(next);
          return;
        }
      }
    },
    [resolvedOptions, highlightedIndex]
  );

  const handleTriggerKeyDown = (e: React.KeyboardEvent<HTMLButtonElement>) => {
    if (disabled) return;
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      if (!open) setOpen(true);
      else moveHighlight(1);
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      if (!open) setOpen(true);
      else moveHighlight(-1);
    } else if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      if (!open) {
        setOpen(true);
      } else if (highlightedIndex >= 0 && resolvedOptions[highlightedIndex]) {
        commitSelection(resolvedOptions[highlightedIndex]);
      } else {
        setOpen(false);
      }
    } else if (e.key === 'Tab' && open) {
      setOpen(false);
    }
  };

  return (
    <div className={cn('relative inline-flex items-center max-w-full min-w-0', containerClassName)}>
      {name && <input type="hidden" name={name} value={currentValue} />}
      <button
        ref={triggerRef}
        id={id}
        type="button"
        role="combobox"
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-label={ariaLabel}
        title={title}
        disabled={disabled}
        onClick={() => !disabled && setOpen((prev) => !prev)}
        onKeyDown={handleTriggerKeyDown}
        onFocus={onFocus as unknown as React.FocusEventHandler<HTMLButtonElement>}
        onBlur={onBlur as unknown as React.FocusEventHandler<HTMLButtonElement>}
        className={cn(
          'w-full min-w-0 overflow-hidden h-8 relative inline-flex items-center justify-between text-left bg-white text-[#111111] text-[13px] font-medium pl-3 pr-8 border border-[#E5E5E7] rounded-lg transition-[border-color,box-shadow,background-color,transform] duration-150 ease-apple hover:border-[#C7C7CC] hover:bg-[#FAFAFB] active:scale-[0.99] focus:outline-none focus:border-[#111111] focus:ring-2 focus:ring-[#111111]/10 disabled:opacity-50 disabled:bg-[#F7F7F8] disabled:pointer-events-none',
          open && 'border-[#111111] ring-2 ring-[#111111]/10',
          className
        )}
      >
        <span className="flex-1 min-w-0 block">
          <span className="truncate block">
            {selectedOption ? selectedOption.label : ''}
          </span>
          {longestLabel && (
            <span
              aria-hidden="true"
              className="block h-0 overflow-hidden invisible whitespace-nowrap pointer-events-none select-none"
            >
              {longestLabel}
            </span>
          )}
        </span>
        <ChevronDown
          className={cn(
            'w-3.5 h-3.5 text-[#6E6E73] absolute right-2.5 top-1/2 -translate-y-1/2 pointer-events-none transition-transform duration-200 ease-apple',
            open && 'rotate-180 text-[#111111]'
          )}
          strokeWidth={1.5}
        />
      </button>

      {mounted &&
        menuStyle &&
        typeof document !== 'undefined' &&
        createPortal(
          <div
            ref={menuRef}
            role="listbox"
            style={{
              position: 'fixed',
              top: menuStyle.openUpward ? undefined : `${menuStyle.top}px`,
              bottom: menuStyle.openUpward
                ? `${Math.max(12, window.innerHeight - menuStyle.top)}px`
                : undefined,
              left: `${menuStyle.left}px`,
              width: `${menuStyle.width}px`,
            }}
            className={cn(
              'z-[70] bg-white border border-[#E5E5E7] rounded-xl shadow-elevated p-1 max-h-64 overflow-y-auto focus:outline-none transition-[opacity,transform] ease-apple will-change-[transform,opacity]',
              menuStyle.openUpward ? 'origin-bottom' : 'origin-top',
              visible
                ? 'opacity-100 translate-y-0 scale-100 duration-200'
                : menuStyle.openUpward
                  ? 'opacity-0 translate-y-1.5 scale-[0.98] duration-150 pointer-events-none'
                  : 'opacity-0 -translate-y-1.5 scale-[0.98] duration-150 pointer-events-none'
            )}
          >
            {resolvedOptions.length === 0 ? (
              <div className="px-2.5 py-2 text-[12px] text-[#6E6E73]">No options</div>
            ) : (
              resolvedOptions.map((opt, idx) => {
                const isSelected = opt.value === currentValue;
                const isHighlighted = idx === highlightedIndex;
                return (
                  <button
                    key={`${opt.value}-${idx}`}
                    type="button"
                    role="option"
                    aria-selected={isSelected}
                    disabled={opt.disabled}
                    onMouseEnter={() => !opt.disabled && setHighlightedIndex(idx)}
                    onClick={() => commitSelection(opt)}
                    className={cn(
                      'w-full flex items-center justify-between gap-2 text-left px-2.5 py-1.5 rounded-lg text-[13px] transition-[background-color,color,transform] duration-150 ease-apple active:scale-[0.985]',
                      opt.disabled
                        ? 'text-[#A1A1AA] cursor-not-allowed opacity-60'
                        : isSelected
                          ? 'bg-[#F7F7F8] text-[#111111] font-medium'
                          : isHighlighted
                            ? 'bg-[#F7F7F8] text-[#111111]'
                            : 'text-[#6E6E73] hover:bg-[#F7F7F8] hover:text-[#111111]'
                    )}
                  >
                    <span className="truncate">{opt.label}</span>
                    {isSelected && (
                      <Check
                        className="w-3.5 h-3.5 text-[#111111] shrink-0 transition-transform duration-150 ease-apple"
                        strokeWidth={1.75}
                      />
                    )}
                  </button>
                );
              })
            )}
          </div>,
          document.body
        )}
    </div>
  );
};
