'use client';

import { useState } from 'react';
import { Check, Clipboard, Github, Package } from 'lucide-react';
import {
  CodeBlock,
  CodeBlockTab,
  CodeBlockTabs,
  CodeBlockTabsList,
  CodeBlockTabsTrigger,
  Pre,
} from 'fumadocs-ui/components/codeblock';

type Source = 'cargo' | 'github';

const githubUrl = 'https://github.com/prasunghimire404/Zenuro.git';
const commands: Record<Source, string> = {
  cargo: 'cargo add zenuro',
  github: `git clone ${githubUrl}`,
};

export function InstallCommand() {
  const [source, setSource] = useState<Source>('cargo');
  const [copyStatus, setCopyStatus] = useState<'idle' | 'copied' | 'failed'>('idle');

  async function copyCommand() {
    const command = commands[source];
    try {
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(command);
      } else {
        throw new Error('Clipboard API unavailable');
      }
      setCopyStatus('copied');
    } catch {
      const field = document.createElement('textarea');
      field.value = command;
      field.setAttribute('readonly', '');
      field.style.position = 'fixed';
      field.style.opacity = '0';
      document.body.appendChild(field);
      field.select();
      const copied = document.execCommand('copy');
      field.remove();
      setCopyStatus(copied ? 'copied' : 'failed');
    }
    window.setTimeout(() => setCopyStatus('idle'), 1800);
  }

  return (
    <CodeBlockTabs
      value={source}
      onValueChange={(value) => setSource(value as Source)}
      className="overflow-hidden"
    >
      <div className="flex items-center border-b px-0">
        <CodeBlockTabsList className="min-w-0 flex-1 gap-0 border-0 px-0">
          <CodeBlockTabsTrigger value="cargo" className="rounded-none px-3 py-3 data-active:bg-fd-primary/15 data-active:text-fd-primary"><Package aria-hidden="true" />Cargo</CodeBlockTabsTrigger>
          <CodeBlockTabsTrigger value="github" className="rounded-none px-3 py-3 data-active:bg-fd-primary/15 data-active:text-fd-primary"><Github aria-hidden="true" />GitHub</CodeBlockTabsTrigger>
        </CodeBlockTabsList>
        <button
          type="button"
          onClick={copyCommand}
          aria-label={copyStatus === 'copied' ? 'Copied command' : copyStatus === 'failed' ? 'Copy failed' : 'Copy command'}
          title={copyStatus === 'copied' ? 'Copied' : copyStatus === 'failed' ? 'Copy failed' : 'Copy command'}
          className="rounded-md p-1.5 text-fd-muted-foreground transition-colors hover:bg-fd-accent hover:text-fd-accent-foreground"
        >
          {copyStatus === 'copied' ? <Check className="size-4" /> : <Clipboard className="size-4" />}
        </button>
      </div>
      <CodeBlockTab value="cargo">
        <CodeBlock allowCopy={false}>
          <Pre className="whitespace-pre px-4"><code className="!flex-row !flex-nowrap !whitespace-pre"><span className="text-fd-primary">cargo</span> add zenuro</code></Pre>
        </CodeBlock>
      </CodeBlockTab>
      <CodeBlockTab value="github">
        <CodeBlock allowCopy={false}>
          <Pre className="whitespace-pre px-4"><code className="!flex-row !flex-nowrap !whitespace-pre"><span className="text-fd-primary">git</span> clone <span className="text-fd-primary">{githubUrl}</span></code></Pre>
        </CodeBlock>
      </CodeBlockTab>
    </CodeBlockTabs>
  );
}
