import Link from "next/link";
import { Container } from "@/components/ui/container";

export function AnnouncementBar() {
  return (
    <div className="border-b border-line bg-panel">
      <Container className="flex h-[38px] items-center justify-center gap-2.5 text-[13px] text-muted">
        <span
          aria-hidden="true"
          className="inline-block h-[5px] w-[5px] rounded-full bg-accent"
        />
        <b className="font-semibold text-ink">
          Voice-first career readiness
        </b>
        <Link href="/setup" className="text-muted hover:text-ink">
          Start a realistic mock interview →
        </Link>
      </Container>
    </div>
  );
}
