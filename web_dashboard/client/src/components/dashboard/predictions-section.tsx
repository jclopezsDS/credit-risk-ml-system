import { useState } from "react";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import PredictionsDistribution from "./predictions-distribution";
import PredictionsTable from "./predictions-table";

// Sample prediction data - in a real app, this would come from an API or context
const samplePredictions = Array.from({ length: 100 }, (_, i) => ({
  SK_ID_CURR: `LOAN${100000 + i}`,
  TARGET: Math.random() // Random probability between 0 and 1
}));

export default function PredictionsSection() {
  const [activeTab, setActiveTab] = useState("distribution");
  
  return (
    <div className="space-y-4">
      <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center gap-4">
        <div>
          <h2 className="text-3xl font-bold tracking-tight">Predictions</h2>
          <p className="text-muted-foreground">
            Analyze default probabilities across the loan applicant population
          </p>
        </div>
      </div>
      
      <Tabs 
        value={activeTab} 
        onValueChange={setActiveTab}
        className="w-full"
      >
        <TabsList className="grid w-full sm:w-[400px] grid-cols-2">
          <TabsTrigger value="distribution">Distribution</TabsTrigger>
          <TabsTrigger value="table">Data Table</TabsTrigger>
        </TabsList>
        <TabsContent value="distribution" className="mt-4">
          <PredictionsDistribution data={samplePredictions} />
        </TabsContent>
        <TabsContent value="table" className="mt-4">
          <PredictionsTable data={samplePredictions} />
        </TabsContent>
      </Tabs>
    </div>
  );
}
