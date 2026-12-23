import React from 'react';
import { cn } from './cn';

export interface SkeletonProps extends React.HTMLAttributes<HTMLDivElement> {
  rounded?: 'sm' | 'md' | 'lg' | 'xl' | 'full';
}

export const Skeleton: React.FC<SkeletonProps> = ({
  rounded = 'md',
  className,
  ...props
}) => {
  const radiusCls =
    rounded === 'full'
      ? 'rounded-full'
      : rounded === 'xl'
        ? 'rounded-xl'
        : rounded === 'lg'
          ? 'rounded-lg'
          : rounded === 'sm'
            ? 'rounded'
            : 'rounded-md';

  return (
    <div
      className={cn('animate-pulse bg-[#F7F7F8]', radiusCls, className)}
      {...props}
    />
  );
};
