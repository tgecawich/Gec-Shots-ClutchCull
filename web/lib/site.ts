// The one public address of the site, used for canonical links, the sitemap,
// robots.txt and link previews.
//
// It has to be the domain that actually resolves. An earlier value pointed at
// clutchcull.app, which does not exist, and that silently broke every link
// preview. If a custom domain is ever added, set NEXT_PUBLIC_SITE_URL in Vercel
// and redeploy: every URL the site tells search engines about follows from this.
export const SITE_URL = (process.env.NEXT_PUBLIC_SITE_URL || "https://gec-shots-clutch-cull.vercel.app").replace(/\/$/, "");
