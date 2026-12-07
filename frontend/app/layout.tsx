import type { Metadata } from "next";
import { IBM_Plex_Sans, JetBrains_Mono } from "next/font/google";
import "./globals.css";
import { Navbar } from "@/components/navigation/Navbar";

const ibmPlexSans = IBM_Plex_Sans({
  subsets: ["latin"],
  weight: ["400", "500", "600"],
  variable: "--font-sans",
  display: "swap",
});

const jetBrainsMono = JetBrains_Mono({
  subsets: ["latin"],
  weight: ["400", "500"],
  variable: "--font-mono",
  display: "swap",
});

export const metadata: Metadata = {
  title: "R2C-MAPPO Studio | Multi-AMR Fleet Coordination Workbench",
  description:
    "Live multi-AMR digital twin, stochastic RF channel telemetry, and 500K MARL benchmark workbench",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" className={`${ibmPlexSans.variable} ${jetBrainsMono.variable}`}>
      <body className="h-screen w-screen overflow-hidden bg-[#f5f7fa] text-[#111827] flex flex-col lg:flex-row font-sans">
        <Navbar />
        <main className="flex-1 min-w-0 overflow-hidden flex flex-col bg-[#f5f7fa]">
          {children}
        </main>
      </body>
    </html>
  );
}
