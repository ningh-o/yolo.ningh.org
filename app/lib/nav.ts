import { BookA, BookOpen, Boxes, GitBranch, Home, Info, ScanEye, SlidersHorizontal } from 'lucide-react';
import type { ComponentType } from 'react';

export interface NavItem {
  to: string;
  label: string;
  icon: ComponentType<{ size?: number; strokeWidth?: number }>;
}

export interface NavGroup {
  label: string;
  items: NavItem[];
}

export const NAV_GROUPS: NavGroup[] = [
  {
    label: 'Intro',
    items: [
      { to: '/', label: 'Home', icon: Home },
      { to: '/timeline', label: 'Evolution', icon: GitBranch },
    ],
  },
  {
    label: 'Learn',
    items: [
      { to: '/learn', label: 'Curriculum', icon: BookOpen },
      { to: '/compare', label: 'Compare', icon: SlidersHorizontal },
      { to: '/glossary', label: 'Glossary', icon: BookA },
    ],
  },
  {
    label: 'Showcase',
    items: [
      { to: '/playground', label: 'Playground', icon: ScanEye },
      { to: '/zoo', label: 'Model zoo', icon: Boxes },
    ],
  },
  {
    label: 'About',
    items: [{ to: '/about', label: 'About & license', icon: Info }],
  },
];

export const ROUTE_LABELS: { prefix: string; label: string; eyebrow: string }[] = [
  { prefix: '/playground', label: 'Playground', eyebrow: 'Real-time inference' },
  { prefix: '/zoo', label: 'Model zoo', eyebrow: 'Checkpoints' },
  { prefix: '/learn', label: 'Curriculum', eyebrow: 'Learn' },
  { prefix: '/timeline', label: 'Evolution', eyebrow: 'History' },
  { prefix: '/compare', label: 'Compare', eyebrow: 'Architectures' },
  { prefix: '/glossary', label: 'Glossary', eyebrow: 'Reference' },
  { prefix: '/about', label: 'About', eyebrow: 'License & limits' },
  { prefix: '/', label: 'Home', eyebrow: 'Introduction' },
];

export function routeLabel(pathname: string): { label: string; eyebrow: string } {
  const match = ROUTE_LABELS.find((entry) => pathname === entry.prefix || pathname.startsWith(`${entry.prefix}/`));
  return match ?? { label: 'Not found', eyebrow: '404' };
}
