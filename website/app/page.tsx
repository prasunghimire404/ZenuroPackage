import { HomeLayout } from 'fumadocs-ui/layouts/home';
import { ArrowRight, Box, BrainCircuit, Database, Server } from 'lucide-react';
import { InstallCommand } from '@/components/install-command';
import { TrainingDemo } from '@/components/training-demo';
import { ButtonLink } from '@/components/ui/button';
import { layoutOptions, repo } from '@/lib/layout';
import { siteUrl } from '@/lib/seo';

const structuredData = {
  '@context': 'https://schema.org',
  '@type': 'SoftwareSourceCode',
  name: 'Zenuro',
  description: 'A modular Rust machine learning framework for tensors, automatic differentiation, neural networks, GPU compute, data pipelines, and model inference.',
  url: siteUrl,
  codeRepository: repo,
  programmingLanguage: 'Rust',
  runtimePlatform: 'Rust 2021',
  version: '1.0.0',
  license: [
    'https://opensource.org/license/mit/',
    'https://www.apache.org/licenses/LICENSE-2.0',
  ],
};

const areas = [
  { icon: Box, name: 'Numerics', text: 'Tensors on CPU and GPU, linear algebra and autograd.' },
  { icon: BrainCircuit, name: 'Models', text: 'Neural networks, classical ML, vision and transformers.' },
  { icon: Database, name: 'Data', text: 'CSV and Parquet loading, preprocessing and tokenization.' },
  { icon: Server, name: 'Production', text: 'Checkpoints, quantization, serving and monitoring.' },
];

export default function Home() {
  return (
    <HomeLayout {...layoutOptions} nav={{ ...layoutOptions.nav, transparentMode: 'none' }}>
      <main className="w-full">
        <script type="application/ld+json" dangerouslySetInnerHTML={{ __html: JSON.stringify(structuredData) }} />
        <section className="-mt-14 border-b bg-[linear-gradient(to_bottom,rgb(146_150_255/0.22),rgb(146_150_255/0.08)_45%,transparent_85%)] pt-14">
          <div className="mx-auto flex max-w-4xl flex-col items-center px-6 py-20 text-center sm:py-28">
            <h1 className="text-balance text-4xl font-bold tracking-tight sm:text-6xl">
              Machine learning in Rust, from tensor to server
            </h1>
            <p className="mt-6 max-w-xl text-balance text-lg text-fd-muted-foreground">
              A modular Rust framework for tensors, automatic differentiation, neural networks, GPU compute, data pipelines, and model inference.
            </p>
            <div className="mt-8 flex flex-wrap justify-center gap-3">
              <ButtonLink href="/docs">Get started<ArrowRight className="size-4" /></ButtonLink>
              <ButtonLink href={repo} variant="outline">View on GitHub</ButtonLink>
            </div>
            <div className="mt-8 w-full max-w-none text-left">
              <InstallCommand />
            </div>
            <div className="mt-14 w-full">
              <TrainingDemo />
            </div>
          </div>
        </section>
        <ul className="mx-auto grid max-w-5xl gap-x-8 gap-y-10 px-6 py-16 sm:grid-cols-2 lg:grid-cols-4">
          {areas.map(({ icon: Icon, name, text }) => (
            <li key={name}>
              <Icon className="size-6 text-fd-primary" />
              <h2 className="mt-4 font-semibold">{name}</h2>
              <p className="mt-1 text-sm leading-6 text-fd-muted-foreground">{text}</p>
            </li>
          ))}
        </ul>
      </main>
    </HomeLayout>
  );
}
