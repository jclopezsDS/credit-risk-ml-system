import { PieChart, Pie, Cell, ResponsiveContainer } from "recharts";
import { PieChart as PieChartIcon } from "lucide-react";
import { Card, CardContent, CardHeader } from "@/components/ui/card";
import { classBalanceData } from "@/lib/data";

const COLORS = ['hsl(221 83% 53%)', 'hsl(0 84% 60%)'];

export default function ClassBalanceCard() {
  const chartData = classBalanceData.map((item: any) => ({
    name: item.class === 0 ? 'No Default' : 'Default',
    value: item.count,
    percentage: item.percentage
  }));

  return (
    <Card className="bg-card rounded-xl border border-border" data-testid="card-class-balance">
      <CardHeader className="flex flex-row items-center justify-between pb-2">
        <div>
          <h2 className="text-xl font-semibold text-foreground" data-testid="text-class-balance-title">
            Class Balance Distribution
          </h2>
          <p className="text-sm text-muted-foreground">Target variable distribution in dataset</p>
        </div>
        <div className="bg-accent rounded-lg p-2">
          <PieChartIcon className="w-5 h-5 text-accent-foreground" />
        </div>
      </CardHeader>
      <CardContent>
        <div className="h-[300px]">
          <ResponsiveContainer width="100%" height="100%">
            <PieChart>
              <Pie
                data={chartData}
                cx="50%"
                cy="50%"
                innerRadius={60}
                outerRadius={120}
                paddingAngle={2}
                dataKey="value"
              >
                {chartData.map((entry: any, index: number) => (
                  <Cell key={`cell-${index}`} fill={COLORS[index % COLORS.length]} />
                ))}
              </Pie>
            </PieChart>
          </ResponsiveContainer>
        </div>
        <div className="mt-4 grid grid-cols-2 gap-4">
          <div className="flex items-center space-x-2" data-testid="legend-no-default">
            <div className="w-3 h-3 bg-primary rounded-full"></div>
            <span className="text-sm text-muted-foreground">No Default: 92.0%</span>
          </div>
          <div className="flex items-center space-x-2" data-testid="legend-default">
            <div className="w-3 h-3 bg-destructive rounded-full"></div>
            <span className="text-sm text-muted-foreground">Default: 8.0%</span>
          </div>
        </div>
      </CardContent>
    </Card>
  );
}
