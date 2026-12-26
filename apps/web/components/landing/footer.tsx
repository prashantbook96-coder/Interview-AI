import Link from "next/link";
import { Container } from "@/components/ui/container";
import { BrandMark } from "@/components/ui/brand-mark";

type FooterLink = { href: string; label: string };

function FooterCol({ title, links }: { title: string; links: FooterLink[] }) {
  return (
    <div>
      <h4 className="mb-3.5 font-mono text-[12px] uppercase tracking-[0.08em] text-faint">
        {title}
      </h4>
      {links.map((link) => (
        <Link
          key={link.label}
          href={link.href}
          className="mb-2.5 block text-sm text-ink-soft hover:text-ink"
        >
          {link.label}
        </Link>
      ))}
    </div>
  );
}

const PRODUCT_LINKS: FooterLink[] = [
  { href: "#how", label: "How it works" },
  { href: "#product", label: "Features" },
  { href: "#readiness", label: "Career readiness" },
  { href: "#faq", label: "FAQ" },
];

const PRACTICE_LINKS: FooterLink[] = [
  { href: "/setup", label: "Start an interview" },
  { href: "/avatars", label: "Interviewers" },
  { href: "/login", label: "Sign in" },
  { href: "/signup", label: "Create account" },
];

const PLATFORM_LINKS: FooterLink[] = [
  { href: "#how", label: "Voice-first practice" },
  { href: "#product", label: "Adaptive scoring" },
  { href: "#product", label: "Study coach" },
];

export function Footer() {
  return (
    <footer className="mt-[30px] border-t border-line pt-[54px] pb-10">
      <Container>
        <div className="mb-9 grid grid-cols-2 gap-[30px] md:grid-cols-[2fr_1fr_1fr_1fr]">
          <div>
            <div className="mb-3 flex items-center gap-[9px]">
              <BrandMark size={22} />
              <span className="text-[17px] font-semibold tracking-[-0.01em]">
                Interview AI
              </span>
            </div>
            <p className="max-w-[280px] text-sm text-muted">
              An AI-powered, voice-first mock interview and career-readiness
              platform.
            </p>
          </div>
          <FooterCol title="Product" links={PRODUCT_LINKS} />
          <FooterCol title="Practice" links={PRACTICE_LINKS} />
          <FooterCol title="Platform" links={PLATFORM_LINKS} />
        </div>
        <div className="flex flex-wrap items-center justify-between gap-2.5 border-t border-line pt-[22px] text-[13px] text-faint">
          <span>© 2026 Interview AI</span>
          <span className="font-mono">Voice-first career readiness</span>
        </div>
      </Container>
    </footer>
  );
}
