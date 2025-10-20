import { useState } from "react";
import Header from "@/components/layout/header";
import Footer from "@/components/layout/footer";
import HeroSection from "@/components/dashboard/hero-section";
import DataSourceBanner from "@/components/dashboard/data-source-banner";
import ClassBalanceCard from "@/components/dashboard/class-balance-card";
import FeatureImportanceCard from "@/components/dashboard/feature-importance-card";
import FeatureStatisticsCard from "@/components/dashboard/feature-statistics-card";
import PredictionsSection from "@/components/dashboard/predictions-section";
import CaseStudyCard from "@/components/dashboard/case-study-card";
import ReportsGallery from "@/components/dashboard/reports-gallery";
import NotebookModal from "@/components/dashboard/notebook-modal";
import { caseStudies } from "@/lib/data";

export default function Home() {
  const [selectedNotebook, setSelectedNotebook] = useState<string | null>(null);
  const [isModalOpen, setIsModalOpen] = useState(false);

  const handleNotebookClick = (notebookId: string) => {
    setSelectedNotebook(notebookId);
    setIsModalOpen(true);
  };

  const handleCloseModal = () => {
    setIsModalOpen(false);
    setSelectedNotebook(null);
  };
  return (
    <div className="min-h-screen bg-background font-sans antialiased">
      <Header />
      
      <main className="container mx-auto max-w-screen-2xl px-4 py-6 space-y-8">
        <HeroSection />
        <DataSourceBanner />
        
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <ClassBalanceCard />
          <FeatureImportanceCard />
        </div>
        
        <FeatureStatisticsCard />
        <PredictionsSection />
        <CaseStudyCard caseStudies={caseStudies} />
        <ReportsGallery onNotebookClick={handleNotebookClick} />
      </main>
      
      <Footer />
      <NotebookModal 
        isOpen={isModalOpen}
        notebookId={selectedNotebook}
        onClose={handleCloseModal}
      />
    </div>
  );
}
