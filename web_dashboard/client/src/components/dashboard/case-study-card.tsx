import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { ChevronLeft, ChevronRight } from "lucide-react";

interface CaseStudy {
  id: string;
  title: string;
  description: string;
  findings: string[];
  impact: string;
}

interface CaseStudyCardProps {
  caseStudies: CaseStudy[];
}

export default function CaseStudyCard({ caseStudies }: CaseStudyCardProps) {
  // Simplificamos el componente para descartar problemas
  return (
    <Card className="w-full">
      <CardHeader>
        <CardTitle className="text-2xl font-bold">Case Studies</CardTitle>
        <CardDescription>
          Explore representative loan applicant profiles and risk factors
        </CardDescription>
      </CardHeader>
      
      <CardContent>
        <div className="space-y-4">
          <div>
            <h3 className="text-xl font-semibold mb-2">Ideal Low-Risk Applicant</h3>
            <p className="text-muted-foreground">This applicant represents an ideal low-risk profile with strong external source scores and positive payment history.</p>
          </div>
          
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <div className="border rounded-lg p-4">
              <h4 className="font-medium mb-2">External Source Score</h4>
              <p className="font-semibold">High</p>
              <p className="text-sm text-muted-foreground">Strong external credit rating indicating reliability</p>
            </div>
            
            <div className="border rounded-lg p-4">
              <h4 className="font-medium mb-2">Payment History</h4>
              <p className="font-semibold">Excellent</p>
              <p className="text-sm text-muted-foreground">Consistent on-time payments with no delays</p>
            </div>
            
            <div className="border rounded-lg p-4">
              <h4 className="font-medium mb-2">Employment Duration</h4>
              <p className="font-semibold">Long-term</p>
              <p className="text-sm text-muted-foreground">Stable employment history indicating financial stability</p>
            </div>
          </div>
          
          <div className="flex justify-between pt-4">
            <Button variant="outline" className="flex items-center gap-2">
              <ChevronLeft className="h-4 w-4" />
              Previous Case
            </Button>
            <Button variant="outline" className="flex items-center gap-2">
              Next Case
              <ChevronRight className="h-4 w-4" />
            </Button>
          </div>
        </div>
      </CardContent>
    </Card>
  );
}