import type { MetadataRoute } from "next";
import { SITE_URL } from "@/lib/site";

// Served at /robots.txt. Before this existed the path returned a 404, and the
// site had no sitemap either, so a search engine had no list of pages and no
// link to follow. A check of Google's index found zero pages from this domain.
//
// /classic is deliberately NOT disallowed here. It carries a `noindex` tag, and
// a crawler has to be allowed to fetch a page in order to read that tag;
// blocking it would leave the URL eligible to be indexed from links alone.
export default function robots(): MetadataRoute.Robots {
  return {
    rules: [{ userAgent: "*", allow: "/", disallow: ["/api/"] }],
    sitemap: `${SITE_URL}/sitemap.xml`,
    host: SITE_URL,
  };
}
