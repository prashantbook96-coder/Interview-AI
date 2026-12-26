import type { ReactNode } from "react";
import { cookies } from "next/headers";
import { Fraunces, Inter, JetBrains_Mono } from "next/font/google";
import "./globals.css";

const inter = Inter({
  subsets: ["latin"],
  weight: ["400", "500", "600"],
  variable: "--font-inter",
  display: "swap",
});

const fraunces = Fraunces({
  subsets: ["latin"],
  weight: ["400", "500", "600"],
  variable: "--font-fraunces",
  display: "swap",
});

const jetbrains = JetBrains_Mono({
  subsets: ["latin"],
  weight: ["400", "500"],
  variable: "--font-jetbrains",
  display: "swap",
});

export const metadata = {
  metadataBase: new URL(
    process.env.NEXT_PUBLIC_SITE_URL ?? "https://interviewai.app",
  ),
  title: {
    default: "Interview AI — Voice-First AI Mock Interview Platform",
    template: "%s · Interview AI",
  },
  description:
    "An AI-powered, voice-first mock interview and career-readiness platform. Practice out loud with role-specific questions, adaptive follow-ups, and structured coaching.",
  applicationName: "Interview AI",
  openGraph: {
    title: "Interview AI — Voice-First AI Mock Interview Platform",
    description:
      "An AI-powered, voice-first mock interview and career-readiness platform. Practice out loud, then pass the real one.",
    url: "/",
    siteName: "Interview AI",
    type: "website",
  },
  twitter: {
    card: "summary_large_image",
    title: "Interview AI — Voice-First AI Mock Interview Platform",
    description:
      "An AI-powered, voice-first mock interview and career-readiness platform. Practice out loud, then pass the real one.",
  },
};

export default async function RootLayout({
  children,
}: {
  children: ReactNode;
}) {
  // Screen readers pick pronunciation from `lang` — resolve it from the same
  // `locale` cookie the LanguageToggle writes (EN default).
  const store = await cookies();
  const lang = store.get("locale")?.value === "vi" ? "vi" : "en";
  return (
    <html
      lang={lang}
      className={`${inter.variable} ${fraunces.variable} ${jetbrains.variable}`}
    >
      <body className="font-sans">
        <noscript>
          <style
            dangerouslySetInnerHTML={{
              __html: ".reveal{opacity:1!important;transform:none!important}",
            }}
          />
        </noscript>
        {children}
      </body>
    </html>
  );
}
