import { TrendingUp } from "lucide-react";
import { Card, CardContent, CardHeader } from "@/components/ui/card";
import { featureStatisticsData } from "@/lib/data";

export default function FeatureStatisticsCard() {
  return (
    <Card className="bg-card rounded-xl border border-border" data-testid="card-feature-statistics">
      <CardHeader className="flex flex-row items-center justify-between pb-2">
        <div>
          <h2 className="text-xl font-semibold text-foreground" data-testid="text-feature-statistics-title">
            Feature Statistics
          </h2>
          <p className="text-sm text-muted-foreground">Statistical distributions for top features</p>
        </div>
        <div className="bg-accent rounded-lg p-2">
          <TrendingUp className="w-5 h-5 text-accent-foreground" />
        </div>
      </CardHeader>
      <CardContent>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead className="border-b border-border">
              <tr className="text-left">
                <th className="pb-3 font-medium text-foreground">Feature</th>
                <th className="pb-3 font-medium text-foreground text-right">Mean</th>
                <th className="pb-3 font-medium text-foreground text-right">Std</th>
                <th className="pb-3 font-medium text-foreground text-right">Min</th>
                <th className="pb-3 font-medium text-foreground text-right">Max</th>
                <th className="pb-3 font-medium text-foreground text-right">Missing %</th>
                <th className="pb-3 font-medium text-foreground text-right">Unique</th>
              </tr>
            </thead>
            <tbody className="text-muted-foreground">
              {featureStatisticsData.map((stat: any, index: number) => (
                <tr key={stat.feature} className="border-b border-border/50" data-testid={`row-feature-${index}`}>
                  <td className="py-3 font-medium">{stat.feature}</td>
                  <td className="py-3 text-right">{stat.mean.toFixed(3)}</td>
                  <td className="py-3 text-right">{stat.std.toFixed(3)}</td>
                  <td className="py-3 text-right">{stat.min.toFixed(3)}</td>
                  <td className="py-3 text-right">{stat.max.toFixed(3)}</td>
                  <td className="py-3 text-right">{(stat.missing_rate * 100).toFixed(1)}%</td>
                  <td className="py-3 text-right">{stat.unique_values}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </CardContent>
    </Card>
  );
}
