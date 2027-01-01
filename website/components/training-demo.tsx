'use client';
import { useEffect, useState } from 'react';

const code = `let mut model = Sequential::new()
    .add(Linear::with_seed(2, 8, 101)?)
    .add(Tanh)
    .add(Linear::with_seed(8, 1, 102)?)
    .add(Sigmoid);

let history = Trainer::adam(&mut model, 0.05, Loss::Mse)
    .epochs(400)
    .fit(&x, &y)?;`;

const samples = [['0, 0', 0], ['0, 1', 1], ['1, 0', 1], ['1, 1', 0]] as const;
const TRAIN = 5000;
const HOLD = 2500;

// Illustrative curve for the animation, not measured output
const loss = (t: number) => 0.25 * Math.exp(-5.5 * t) + 0.001;
const point = (t: number) => `${(t * 300).toFixed(1)},${(110 - (loss(t) / 0.251) * 100).toFixed(1)}`;

// Simulated meters. This XOR example trains on the CPU, so the GPU stays idle.
function usage(t: number): [string, number, string][] {
  const busy = t < 1;
  const cpu = busy ? Math.round(68 + 9 * Math.sin(t * 40)) : 4;
  const memory = busy ? Math.round(12 + 6 * Math.min(1, t * 5)) : 12;
  return [['CPU', cpu, `${cpu}%`], ['RAM', memory, `${memory} MB`], ['GPU', 0, 'idle']];
}

export function TrainingDemo() {
  const [t, setT] = useState(1);

  useEffect(() => {
    // Readers who prefer less motion see the finished state
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    let frame = 0;
    let start: number | undefined;
    const tick = (now: number) => {
      start ??= now;
      setT(Math.min(1, ((now - start) % (TRAIN + HOLD)) / TRAIN));
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, []);

  const line = Array.from({ length: Math.floor(t * 80) + 1 }, (_, i) => point(i / 80)).join(' ');

  return (
    <figure className="overflow-hidden rounded-xl border bg-fd-card text-left shadow-lg">
      <div className="grid md:grid-cols-[1.25fr_1fr]">
        <pre className="overflow-x-auto border-b p-5 text-xs leading-6 md:border-b-0 md:border-r">{code}</pre>
        <div className="p-5">
          <div className="flex justify-between text-sm tabular-nums">
            <span>Epoch {Math.round(t * 400)} of 400</span>
            <span className="text-fd-primary">Loss {loss(t).toFixed(4)}</span>
          </div>
          <svg viewBox="-4 0 308 120" className="mt-3 w-full" role="img" aria-label="Training loss falling over 400 epochs">
            <path d="M0 10H300M0 60H300M0 110H300" stroke="currentColor" opacity="0.12" />
            <polyline points={line} fill="none" stroke="#9296ff" strokeWidth="2.5" strokeLinecap="round" />
            <circle cx={point(t).split(',')[0]} cy={point(t).split(',')[1]} r="4" fill="#9296ff" />
          </svg>
          <ul className="mt-4 space-y-2 text-xs tabular-nums">
            {samples.map(([input, target]) => {
              const p = target + (0.5 - target) * Math.exp(-4.5 * t);
              return (
                <li key={input} className="flex items-center gap-3">
                  <span className="w-8">{input}</span>
                  <span className="h-1.5 flex-1 rounded-full bg-fd-muted">
                    <span className="block h-full rounded-full bg-[#9296ff]" style={{ width: `${p * 100}%` }} />
                  </span>
                  <span className="w-8 text-right">{p.toFixed(2)}</span>
                </li>
              );
            })}
          </ul>
          <dl className="mt-4 grid grid-cols-3 gap-3 border-t pt-4 text-xs tabular-nums">
            {usage(t).map(([name, percent, label]) => (
              <div key={name}>
                <dt className="flex justify-between"><span>{name}</span><span className="text-fd-muted-foreground">{label}</span></dt>
                <dd className="mt-1.5 h-1.5 rounded-full bg-fd-muted">
                  <span className="block h-full rounded-full bg-[#9296ff]" style={{ width: `${percent}%` }} />
                </dd>
              </div>
            ))}
          </dl>
        </div>
      </div>
      <figcaption className="border-t px-5 py-3 text-xs text-fd-muted-foreground">
        Illustration of training XOR. Run it: <code>cargo run --manifest-path Zenuro/Cargo.toml -p zenuro --example xor</code>
      </figcaption>
    </figure>
  );
}
