import { AppStatusProvider } from '@/components/app-status';
import Layout from '@/components/layout';
import { LanguageProvider } from '@/lib/i18n';

export default function ShellRoute() {
  return (
    <LanguageProvider>
      <AppStatusProvider>
        <Layout />
      </AppStatusProvider>
    </LanguageProvider>
  );
}
