import type { Metadata } from "next";
import "./globals.css";
import { Navbar } from "@/components/navigation/Navbar";

export const metadata: Metadata = {
  title: "Robotics Simulation Studio | Comm-MAPPO Autonomous Warehouse Digital Twin",
  description:
    "Industrial Multi-Agent Robotic Simulation & Communication-Efficient Reinforcement Learning Studio",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body className="h-screen w-screen overflow-hidden bg-slate-50 text-slate-900 flex flex-col font-sans select-none antialiased">
        <Navbar />
        <main className="flex-1 overflow-hidden flex flex-col bg-slate-50">
          {children}
        </main>
      </body>
    </html>
  );
}
