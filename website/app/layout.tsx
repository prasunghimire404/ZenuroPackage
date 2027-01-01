import type { Metadata } from 'next';
import { DM_Sans, JetBrains_Mono } from 'next/font/google';
import type { ReactNode } from 'react';
import { Provider } from '@/components/provider';
import { absoluteSiteUrl, ogImageUrl, siteUrl } from '@/lib/seo';
import './global.css';

const sans = DM_Sans({ subsets: ['latin'], variable: '--font-dm-sans' });
const mono = JetBrains_Mono({ subsets: ['latin'], variable: '--font-jetbrains-mono' });

const description = 'A modular Rust machine learning framework for tensors, automatic differentiation, neural networks, GPU compute, data pipelines, and model inference.';

export const metadata: Metadata = {
  metadataBase: new URL(siteUrl),
  title: { default: 'Zenuro — Rust Machine Learning Framework', template: '%s | Zenuro' },
  description,
  applicationName: 'Zenuro',
  category: 'developer tools',
  creator: 'Zenuro',
  publisher: 'Zenuro',
  alternates: { canonical: siteUrl },
  robots: {
    index: true,
    follow: true,
    googleBot: {
      index: true,
      follow: true,
      'max-image-preview': 'large',
      'max-snippet': -1,
      'max-video-preview': -1,
    },
  },
  openGraph: {
    type: 'website',
    url: siteUrl,
    siteName: 'Zenuro',
    title: 'Zenuro — Rust Machine Learning Framework',
    description,
    locale: 'en_US',
    images: [{ url: ogImageUrl, width: 1200, height: 630, alt: 'Zenuro, a modular Rust machine learning framework' }],
  },
  twitter: {
    card: 'summary_large_image',
    title: 'Zenuro — Rust Machine Learning Framework',
    description,
    images: [ogImageUrl],
  },
  icons: {
    icon: [
      { url: absoluteSiteUrl('icons/logo-32.png'), sizes: '32x32', type: 'image/png' },
      { url: absoluteSiteUrl('logo.svg'), type: 'image/svg+xml' },
    ],
    apple: [{ url: absoluteSiteUrl('icons/logo-192.png'), sizes: '192x192', type: 'image/png' }],
  },
};

export default function Layout({ children }: { children: ReactNode }) {
  return (
    <html lang="en" className={`${sans.variable} ${mono.variable}`} suppressHydrationWarning>
      <body className="flex min-h-screen flex-col font-sans">
        <Provider>{children}</Provider>
      </body>
    </html>
  );
}
