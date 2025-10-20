import { BarChart, Bar, XAxis, YAxis, ResponsiveContainer, Tooltip, Cell, CartesianGrid } from "recharts";
import { BarChart as BarChartIcon } from "lucide-react";
import { Card, CardContent, CardHeader } from "@/components/ui/card";
import { featureImportanceData } from "@/lib/data";

// Format feature names for better display
const formatFeatureName = (name: string) => {
  // Format with proper capitalization and spaces
  return name
    .replace(/_/g, ' ')
    .split(' ')
    .map(word => word.charAt(0).toUpperCase() + word.slice(1).toLowerCase())
    .join(' ');
};

// Custom tooltip component with full feature name
const CustomTooltip = ({ active, payload, label }: any) => {
  if (active && payload && payload.length) {
    return (
      <div className="bg-background border border-border rounded-lg p-3 shadow-lg">
        <p className="text-sm font-medium text-foreground mb-1">
          {payload[0].payload.fullName}
        </p>
        <p className="text-sm text-muted-foreground">
          SHAP Value: {payload[0].value.toFixed(4)}
        </p>
      </div>
    );
  }
  return null;
};

export default function FeatureImportanceCard() {
  // Get top 10 features by importance and format them
  const chartData = featureImportanceData
    .sort((a, b) => b.value - a.value) // Sort by value in descending order
    .map((item, index) => {
      const formattedName = formatFeatureName(item.name);
      return {
        name: formattedName,
        fullName: formattedName, // Store full formatted name for tooltip
        originalName: item.name,
        value: Number(item.value.toFixed(4)), // Ensure consistent number format
        index
      };
    })
    .reverse(); // Reverse to display in ascending order (bottom to top)

  return (
    <Card className="bg-card rounded-xl border border-border" data-testid="card-feature-importance">
      <CardHeader className="flex flex-row items-center justify-between pb-2">
        <div>
          <h2 className="text-xl font-semibold text-foreground" data-testid="text-feature-importance-title">
            Feature Importance
          </h2>
          <p className="text-sm text-muted-foreground">Top 10 features ranked by SHAP values</p>
        </div>
        <div className="bg-accent rounded-lg p-2">
          <BarChartIcon className="w-5 h-5 text-accent-foreground" />
        </div>
      </CardHeader>
      <CardContent>
        <div className="h-[350px]">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={chartData}
              layout="vertical"
              margin={{ top: 5, right: 30, left: 10, bottom: 5 }}
              barCategoryGap={8}
            >
              <CartesianGrid strokeDasharray="3 3" horizontal={false} />
              <XAxis
                type="number"
                domain={[0, Math.ceil(Math.max(...chartData.map(d => d.value)) * 1.1 * 10) / 10]}
                tickCount={6}
                axisLine={true}
                tickLine={true}
                fontSize={11}
              />
              <YAxis
                dataKey="name"
                type="category"
                axisLine={true}
                tickLine={true}
                width={200}
                fontSize={11}
                tickMargin={8}
                tick={(props) => {
                  const { x, y, payload } = props;
                  // Highlight the top feature with bold text
                  const isTopFeature = payload.value === chartData[chartData.length-1].name;
                  return (
                    <g transform={`translate(${x},${y})`}>
                      <text
                        x={-5}
                        y={0}
                        dy={4}
                        textAnchor="end"
                        fill={isTopFeature ? "#333" : "#666"}
                        fontSize={11}
                        fontWeight={isTopFeature ? "600" : "400"}
                      >
                        {payload.value}
                      </text>
                    </g>
                  );
                }}
              />
              <Tooltip 
                content={<CustomTooltip />} 
                cursor={{ fill: 'rgba(0, 0, 0, 0.1)' }} 
                wrapperStyle={{ zIndex: 1000 }}
              />
              <Bar
                dataKey="value"
                fill="#3b82f6"
                radius={[0, 4, 4, 0]}
                barSize={20}
                isAnimationActive={false}
                minPointSize={2}
              >
                {chartData.map((entry, index) => (
                  <Cell
                    key={`cell-${index}`}
                    fill={`hsl(${210 - index * 5} 90% ${50 + index * 2}%)`}
                  />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
        <div className="mt-4 text-xs text-muted-foreground">
          Mean absolute SHAP values indicating feature contribution to predictions
        </div>
        <div className="mt-2 grid grid-cols-2 gap-2 text-xs">
          <div className="text-muted-foreground">
            <span className="font-medium">Top Feature:</span> {chartData[chartData.length-1].originalName}
          </div>
          <div className="text-muted-foreground">
            <span className="font-medium">SHAP Range:</span> {chartData[0].value.toFixed(4)} - {chartData[chartData.length-1].value.toFixed(4)}
          </div>
        </div>
      </CardContent>
    </Card>
  );
}
