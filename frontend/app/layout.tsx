import type { Metadata, Viewport } from "next";
import type { ReactNode } from "react";
import NavBar from "@/components/NavBar";
import RegisterSW from "@/components/RegisterSW";
import "./globals.css";

export const metadata: Metadata = {
  title: { default: "ABSA Studio", template: "%s · ABSA Studio" },
  description:
    "Aspect-based sentiment analysis with negation handling, confidence scoring and implicit aspect detection.",
  applicationName: "ABSA Studio",
  manifest: "/manifest.webmanifest",
  appleWebApp: { capable: true, title: "ABSA Studio", statusBarStyle: "black-translucent" },
  icons: { icon: "/icons/icon-192.png", apple: "/icons/apple-touch-icon.png" },
};

export const viewport: Viewport = {
  themeColor: "#0f172a",
  width: "device-width",
  initialScale: 1,
  viewportFit: "cover",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen font-sans antialiased">
        <NavBar />
        <main className="mx-auto w-full max-w-6xl px-4 pb-24 pt-6 sm:px-6">{children}</main>
        <RegisterSW />
      </body>
    </html>
  );
}
