import type { Metadata } from "next";

// The app page is a client component, and a client component cannot export
// metadata, so /app used to inherit the home page's title and description and
// looked like a duplicate of it to a search engine. This layout exists only to
// give the tool its own.
export const metadata: Metadata = {
  title: "Cull a shoot",
  description:
    "Drop in a folder of photos, RAW included, and ClutchCull ranks your keepers. Free, no sign-up, and your originals never leave your device.",
  alternates: { canonical: "/app" },
};

export default function AppLayout({ children }: { children: React.ReactNode }) {
  return children;
}
