import type { Metadata } from "next";
import { Archivo, Inter, JetBrains_Mono, Manrope, Space_Grotesk } from "next/font/google";
import { Analytics } from "@vercel/analytics/next";
import "./globals.css";
import { SITE_URL } from "@/lib/site";

// Three roles, like a real tool:
//  - Archivo: headlines. Slightly condensed, editorial/athletic, has actual character.
//  - Inter: UI text. Deliberately invisible so it never competes with photos.
//  - JetBrains Mono: numbers (scores, counts, filenames). Tabular figures stop
//    column jitter and read as instrumentation rather than marketing.
const display = Archivo({ subsets: ["latin"], weight: ["600", "700", "800"], variable: "--font-display" });
const ui = Inter({ subsets: ["latin"], weight: ["400", "500", "600", "700"], variable: "--font-ui" });
const mono = JetBrains_Mono({ subsets: ["latin"], weight: ["400", "500", "700"], variable: "--font-mono" });
//  - Manrope: UI text on the landing page. A rounded humanist, where Inter and
//    IBM Plex both have squared terminals that read as technical documentation.
//    The app and /classic still use Inter; only the landing page is softened.
const soft = Manrope({ subsets: ["latin"], weight: ["400", "500", "600", "700", "800"], variable: "--font-soft" });
//  - Space Grotesk: the live counters. Archivo's figures are plain at display
//    size (its 1 is a bare stem, its 4 and 7 have no character), so six-digit
//    numbers read as filler. Space Grotesk has distinctive numerals and proper
//    tabular figures, so the counters look like instrumentation, not marketing.
const figures = Space_Grotesk({ subsets: ["latin"], weight: ["500", "600", "700"], variable: "--font-figures" });

// SEO: real title/description/OG so searching "ClutchCull" surfaces the site.
export const metadata: Metadata = {
  metadataBase: new URL(SITE_URL),
  // The title is the strongest thing a page tells a search engine about itself,
  // and the old one was the brand plus the slogan: nothing in it said what the
  // product is. This names the thing people actually search for. The slogan
  // still leads the link-preview titles below, where it is read by people.
  title: {
    default: "ClutchCull: Free Photo Culling for Sports Photographers",
    template: "%s | ClutchCull",
  },
  // Stated outright rather than left to the default, so a stray noindex cannot
  // creep in unnoticed. /classic overrides this for itself.
  robots: { index: true, follow: true },
  // Google Search Console ownership check, rendered as
  // <meta name="google-site-verification">. The code is not a secret: it is
  // public in the page source by design, which is why it can live here instead
  // of needing a Vercel setting. It must STAY on the page after verifying;
  // Google re-checks it, and removing it drops the site from Search Console.
  // The env var only exists so a different Google account could take over
  // without a code change.
  verification: {
    google: process.env.GOOGLE_SITE_VERIFICATION || "BdTO2_mjmFOEs7GRIzPnEnDvI1i_Naa2IErgxKV4neI",
  },
  description:
    "ClutchCull culls a full photo shoot in minutes. AI subject detection cuts blurry frames and duplicates and ranks your sharpest keepers, sports, portraits, or events. Free, no sign-up, by Gec Shots.",
  keywords: [
    "photo culling",
    "sports photography",
    "event photography",
    "AI photo culling",
    "cull photos",
    "best photos",
    "ClutchCull",
    "Gec Shots",
  ],
  authors: [{ name: "Gec Shots" }],
  openGraph: {
    title: "ClutchCull, Shoot the moment. Skip the culling.",
    description:
      "Free AI photo culling for photographers. Cut blurry frames and duplicates, keep your sharpest shots, in minutes.",
    url: SITE_URL,
    siteName: "ClutchCull",
    images: ["/og.png"],
    type: "website",
  },
  twitter: {
    card: "summary_large_image",
    title: "ClutchCull, Shoot the Moment. Skip the Culling.",
    description: "Free AI photo culling, cut blurry frames and duplicates, keep your sharpest shots in minutes.",
    images: ["/og.png"],
  },
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${display.variable} ${ui.variable} ${mono.variable} ${soft.variable} ${figures.variable}`}>
      <body>
        {children}
        {/* Cookieless traffic analytics, visitors, referrers, devices.
            Covers the landing page too, which previously tracked nothing. */}
        <Analytics />
      </body>
    </html>
  );
}
