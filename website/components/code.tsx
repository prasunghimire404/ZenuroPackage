'use client';
import { CodeBlock, Pre } from 'fumadocs-ui/components/codeblock';
import { Download } from 'lucide-react';
import type { ComponentProps } from 'react';

export function Code({ ref: _ref, children, ...props }: ComponentProps<typeof CodeBlock>) {
  // Only blocks titled like a file (main.rs, Cargo.toml) can be downloaded
  const name = typeof props.title === 'string' ? props.title.split('/').pop() : undefined;
  const isFile = !!name && /\.\w+$/.test(name);

  function download(button: HTMLElement) {
    const code = button.closest('figure')?.querySelector('pre')?.textContent ?? '';
    const url = URL.createObjectURL(new Blob([code.trimEnd() + '\n'], { type: 'text/plain' }));
    const link = document.createElement('a');
    link.href = url;
    link.download = name!;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 0);
  }

  return (
    <CodeBlock
      {...props}
      Actions={({ className, children: copy }) => (
        <div className={`flex items-center ${className ?? ''}`}>
          {isFile && (
            <button type="button" aria-label={`Download ${name}`} title={`Download ${name}`}
              className="rounded-md p-1.5 text-fd-muted-foreground hover:bg-fd-accent hover:text-fd-accent-foreground"
              onClick={(e) => download(e.currentTarget)}>
              <Download className="size-3.5" />
            </button>
          )}
          {copy}
        </div>
      )}
    >
      <Pre>{children}</Pre>
    </CodeBlock>
  );
}
