import type { Metadata } from "next";
import "./globals.css";
import { Navbar } from "@/components/navigation/Navbar";

export const metadata: Metadata = {
  title: "R2C-MAPPO Studio | Autonomous Warehouse Digital Twin & 500K MARL Analytics",
  description:
    "Communication-Efficient Multi-Agent Reinforcement Learning Digital Twin, 500K Empirical Benchmark Suite, and Telemetry Console",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body className="h-screen w-screen overflow-hidden bg-slate-50 text-slate-900 flex flex-col font-sans antialiased">
        <Navbar />
        <main className="flex-1 overflow-hidden flex flex-col bg-slate-50">
          {children}
        </main>
      </body>
    </html>
  );
}
