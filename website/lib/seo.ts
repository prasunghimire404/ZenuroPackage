const siteOrigin = 'https://prasunghimire404.github.io';
const rawBasePath = process.env.NEXT_PUBLIC_BASE_PATH ?? process.env.BASE_PATH ?? '';
const basePath = rawBasePath.replace(/^\/+|\/+$/g, '');

export const siteUrl = new URL(basePath ? `/${basePath}/` : '/', siteOrigin).toString();
export const ogImageUrl = absoluteSiteUrl('og-image.png');

export function absoluteSiteUrl(path = ''): string {
  return new URL(path.replace(/^\/+/, ''), siteUrl).toString();
}
