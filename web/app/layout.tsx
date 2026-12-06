import type { Metadata, Viewport } from "next";
import "./globals.css";

export const metadata: Metadata = { title: "SpeedLens", description: "Sprint mechanics from side-on video. A coaching aid, not medical advice." };
export const viewport: Viewport = { width: "device-width", initialScale: 1, viewportFit: "cover", themeColor: "#F2F5F7" };

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return <html lang="en"><body>{children}</body></html>;
}
