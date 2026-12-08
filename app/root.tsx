import { useEffect, useState } from 'react';
import {
  isRouteErrorResponse,
  Links,
  Meta,
  Outlet,
  Scripts,
  ScrollRestoration,
  useLocation,
  useRouteError,
} from 'react-router';
import { type Language, localizeError, pick } from '@/lib/i18n';
import { SITE } from '@/lib/site';
import './styles.css';

export const meta = () => [
  { title: `${SITE.name} — real-time detection, in your browser` },
  {
    name: 'description',
    content: SITE.description,
  },
  { property: 'og:title', content: SITE.name },
  { property: 'og:description', content: SITE.description },
];

export function Layout({ children }: { children: React.ReactNode }) {
  const location = useLocation();
  const origin = `https://${SITE.domain}`;
  const canonical = new URL(`${import.meta.env.BASE_URL}${location.pathname.replace(/^\//, '')}`, origin).toString();
  const ogImage = new URL(`${import.meta.env.BASE_URL}og.png`, origin).toString();
  // `data-route` records which route this document was prerendered for. The
  // client bootstrap compares it with the served URL: the static host answers
  // unknown paths with the `/404` HTML, which must be re-rendered rather than
  // hydrated into a second shell (app/entry.client.tsx).
  // `suppressHydrationWarning` covers the language boot script, which may set
  // lang/style on <html> before React hydrates.
  return (
    <html lang="en" className="dark" data-route={location.pathname} suppressHydrationWarning>
      <head>
        <meta charSet="utf-8" />
        <meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover" />
        <meta name="theme-color" content="#07080a" />
        <meta name="color-scheme" content="dark" />
        <meta property="og:type" content="website" />
        <meta property="og:site_name" content={SITE.name} />
        <meta property="og:url" content={canonical} />
        <meta property="og:image" content={ogImage} />
        <meta property="og:image:width" content="1200" />
        <meta property="og:image:height" content="630" />
        <meta name="twitter:card" content="summary_large_image" />
        <meta name="twitter:image" content={ogImage} />
        <link rel="canonical" href={canonical} />
        <link rel="icon" type="image/svg+xml" href={`${import.meta.env.BASE_URL}favicon.svg`} />
        {/*
          First-paint language boot. lang-boot.js is a synchronous script: it
          resolves the visitor's language before the first paint and hides
          the English prerender until React adopts the language after
          hydration. See public/lang-boot.js for the mechanics.
        */}
        <script src={`${import.meta.env.BASE_URL}lang-boot.js`} />
        <Meta />
        <Links />
      </head>
      <body>
        <noscript>
          <div
            style={{
              font: '14px/1.6 system-ui, sans-serif',
              padding: '24px',
              textAlign: 'center',
              color: '#eef0f3',
              background: '#07080a',
            }}
          >
            <span lang="en">
              YOLO Lab needs JavaScript to run models in your browser. The learning pages can be read with it disabled,
              but the lab cannot.
            </span>
            <br />
            <span lang="zh-CN">
              YOLO Lab 需要 JavaScript 才能在浏览器中运行模型。学习页面在禁用 JavaScript 时仍可阅读，但实验功能不可用。
            </span>
          </div>
        </noscript>
        {children}
        <ScrollRestoration />
        <Scripts />
      </body>
    </html>
  );
}

export default function Root() {
  return <Outlet />;
}

export function ErrorBoundary() {
  const error = useRouteError();
  const [language, setLanguage] = useState<Language>('en');
  useEffect(() => {
    const stored = window.localStorage.getItem('yolo-lab-language');
    if (stored === 'zh') setLanguage('zh');
  }, []);
  const message = isRouteErrorResponse(error)
    ? pick(language, `${error.status} ${error.statusText}`, `页面请求失败（${error.status}）。`)
    : localizeError(error, language);
  return (
    <main className="page" style={{ paddingTop: 80 }}>
      <div className="eyebrow">{pick(language, 'Something broke', '出现了故障')}</div>
      <h1 className="display mt-3 text-4xl">{pick(language, 'Outside the frame.', '超出了画面。')}</h1>
      <p className="muted mt-3 max-w-lg text-sm">{message}</p>
      <a className="btn btn-primary mt-6" href={import.meta.env.BASE_URL}>
        {pick(language, 'Back to the lab', '返回实验室')}
      </a>
    </main>
  );
}
