import Link from "next/link";
import { ArrowRight, CheckCircle2 } from "lucide-react";
import { Container } from "@/components/ui/container";
import { Eyebrow } from "@/components/ui/eyebrow";
import { Reveal } from "@/components/ui/reveal";
import { buttonClasses } from "@/components/ui/button";

const AUDIENCE_TRACKS = [
  {
    stage: "Students & Fresh Graduates",
    focus: "Campus placements, core CS, and structured behavioral stories",
  },
  {
    stage: "Job Seekers & Professionals",
    focus: "Role-calibrated technical depth, system design, and trade-offs",
  },
  {
    stage: "Career Switchers",
    focus: "Bridge transferable experience to target job descriptions",
  },
];

export function OpenSource() {
  return (
    <section id="readiness" className="scroll-mt-24 border-t border-line py-[84px]">
      <Container className="grid items-center gap-[54px] md:grid-cols-2">
        <Reveal>
          <Eyebrow>Career readiness</Eyebrow>
          <h2 className="serif my-3.5 text-[36px]">
            Built for every stage of your career.
          </h2>
          <p className="mb-[22px] text-base text-muted">
            Whether you are a college student preparing for your first role, a
            job seeker targeting a competitive team, or a career switcher
            reframing your experience, Interview AI adapts every question to
            your background.
          </p>
          <div className="flex flex-wrap gap-3">
            <Link href="/setup" className={buttonClasses()}>
              Start free <ArrowRight size={16} />
            </Link>
            <Link
              href="/avatars"
              className={buttonClasses({ variant: "out" })}
            >
              Meet the interviewers
            </Link>
          </div>
        </Reveal>

        <Reveal>
          <div className="overflow-hidden rounded-[13px] border border-[#26262B] bg-[#161619] p-6 shadow-[0_24px_50px_-30px_rgba(0,0,0,0.5)]">
            <div className="mb-4 flex items-center justify-between border-b border-[#26262B] pb-3">
              <span className="font-mono text-[12px] uppercase tracking-[0.08em] text-[#9A9AA6]">
                Readiness tracks
              </span>
              <span className="rounded-full bg-[#4338CA]/20 px-2.5 py-0.5 font-mono text-[11px] text-[#A5B4FC]">
                Voice-first
              </span>
            </div>
            <ul className="space-y-4">
              {AUDIENCE_TRACKS.map((track) => (
                <li key={track.stage} className="flex items-start gap-3">
                  <CheckCircle2
                    size={18}
                    className="mt-0.5 shrink-0 text-[#5BBF8B]"
                  />
                  <div>
                    <div className="text-[14.5px] font-medium text-[#F5F4F8]">
                      {track.stage}
                    </div>
                    <div className="text-[13px] text-[#9A9AA6]">
                      {track.focus}
                    </div>
                  </div>
                </li>
              ))}
            </ul>
          </div>
        </Reveal>
      </Container>
    </section>
  );
}
