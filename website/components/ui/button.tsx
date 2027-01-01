import { cva, type VariantProps } from 'class-variance-authority';
import Link from 'next/link';
import type { ComponentProps } from 'react';

const button = cva(
  'inline-flex items-center gap-2 rounded-md px-4 py-2 text-sm font-medium focus-visible:outline-2 focus-visible:outline-offset-2',
  {
    variants: {
      variant: {
        default: 'bg-(--brand) text-[#12123a] hover:opacity-90',
        outline: 'border hover:bg-fd-accent',
      },
    },
    defaultVariants: { variant: 'default' },
  },
);

export function ButtonLink({ variant, className, ...props }: ComponentProps<typeof Link> & VariantProps<typeof button>) {
  return <Link className={button({ variant, className })} {...props} />;
}
