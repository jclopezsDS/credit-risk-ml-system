import { useMemo } from "react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell } from "recharts";

interface PredictionData {
  SK_ID_CURR: string;
  TARGET: number;
}

interface PredictionsDistributionProps {
  data: PredictionData[];
}

export default function PredictionsDistribution({ data }: PredictionsDistributionProps) {
  // Calculate distribution data
  const distributionData = useMemo(() => {
    // Create bins for the distribution (0-10%, 10-20%, etc.)
    const bins = Array.from({ length: 10 }, (_, i) => ({
      range: `${i * 10}-${(i + 1) * 10}%`,
      count: 0,
      min: i * 0.1,
      max: (i + 1) * 0.1
    }));
    
    // Count predictions in each bin
    data.forEach(item => {
      const binIndex = Math.min(Math.floor(item.TARGET * 10), 9);
      bins[binIndex].count++;
    });
    
    return bins;
  }, [data]);

  // Define colors for the bars based on risk level
  const getBarColor = (entry: { min: number; max: number }) => {
    const midpoint = (entry.min + entry.max) / 2;
    if (midpoint < 0.2) return "#22c55e"; // Green for low risk
    if (midpoint < 0.5) return "#eab308"; // Yellow for medium risk
    return "#ef4444"; // Red for high risk
  };

  // Calculate percentage for tooltip
  const totalCount = data.length;
  
  // Custom tooltip
  const CustomTooltip = ({ active, payload }: any) => {
    if (active && payload && payload.length) {
      const data = payload[0].payload;
      const percentage = ((data.count / totalCount) * 100).toFixed(1);
      
      return (
        <div className="bg-white p-3 border rounded-md shadow-md">
          <p className="font-medium">{`Probability: ${data.range}`}</p>
          <p>{`Count: ${data.count} applicants`}</p>
          <p>{`${percentage}% of total`}</p>
        </div>
      );
    }
    return null;
  };

  return (
    <Card className="w-full">
      <CardHeader>
        <CardTitle className="text-2xl font-bold">Default Probability Distribution</CardTitle>
        <CardDescription>
          Distribution of default probabilities across all loan applicants
        </CardDescription>
      </CardHeader>
      <CardContent className="pt-2">
        <div className="h-[350px]">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={distributionData}
              margin={{ top: 20, right: 30, left: 20, bottom: 40 }}
            >
              <CartesianGrid strokeDasharray="3 3" vertical={false} />
              <XAxis 
                dataKey="range" 
                angle={-45} 
                textAnchor="end"
                height={60}
                tick={{ fontSize: 12 }}
              />
              <YAxis 
                label={{ 
                  value: 'Number of Applicants', 
                  angle: -90, 
                  position: 'insideLeft',
                  style: { textAnchor: 'middle' }
                }} 
              />
              <Tooltip content={<CustomTooltip />} />
              <Bar dataKey="count" name="Applicants">
                {distributionData.map((entry, index) => (
                  <Cell key={`cell-${index}`} fill={getBarColor(entry)} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
        <div className="flex justify-center mt-6 gap-6">
          <div className="flex items-center">
            <div className="w-3 h-3 rounded-full bg-green-500 mr-2"></div>
            <span className="text-sm">Low Risk (0-20%)</span>
          </div>
          <div className="flex items-center">
            <div className="w-3 h-3 rounded-full bg-yellow-500 mr-2"></div>
            <span className="text-sm">Medium Risk (20-50%)</span>
          </div>
          <div className="flex items-center">
            <div className="w-3 h-3 rounded-full bg-red-500 mr-2"></div>
            <span className="text-sm">High Risk (50-100%)</span>
          </div>
        </div>
      </CardContent>
    </Card>
  );
}

