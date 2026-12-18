import type { Metadata } from "next";

// The page itself is a client component, which cannot export metadata, so the
// title and description live here.
export const metadata: Metadata = {
  title: "Keep or cut? A photo experiment",
  description:
    "Twenty pairs of sports photos, straight off the camera. Tap the one you would keep. Two minutes, anonymous, and part of a study of how much people agree about photos.",
  alternates: { canonical: "/keep-or-cut" },
};

export default function KeepOrCutLayout({ children }: { children: React.ReactNode }) {
  return children;
}
