import type { MetadataRoute } from 'next';
import { source } from '@/lib/source';
import { absoluteSiteUrl, siteUrl } from '@/lib/seo';

export default function sitemap(): MetadataRoute.Sitemap {
  return [
    { url: siteUrl, changeFrequency: 'weekly', priority: 1 },
    ...source.getPages().map((page) => {
      const path = page.url.replace(/^\/+|\/+$/g, '');
      return {
        url: absoluteSiteUrl(`${path}/`),
        changeFrequency: 'monthly' as const,
        priority: path === 'docs' || path === 'docs/index' ? 0.9 : 0.7,
      };
    }),
  ];
}
