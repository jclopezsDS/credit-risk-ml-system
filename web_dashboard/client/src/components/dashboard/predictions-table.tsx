import { useState, useMemo } from "react";
import { 
  Table, 
  TableBody, 
  TableCell, 
  TableHead, 
  TableHeader, 
  TableRow 
} from "@/components/ui/table";
import { Input } from "@/components/ui/input";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Pagination } from "@/components/ui/pagination";
import { 
  ChevronLeft, 
  ChevronRight, 
  ChevronsLeft, 
  ChevronsRight,
  Search,
  SlidersHorizontal
} from "lucide-react";
import { cn } from "@/lib/utils";

interface PredictionData {
  SK_ID_CURR: string;
  TARGET: number;
}

interface PredictionsTableProps {
  data: PredictionData[];
}

export default function PredictionsTable({ data }: PredictionsTableProps) {
  const [currentPage, setCurrentPage] = useState(1);
  const [searchQuery, setSearchQuery] = useState("");
  const [sortConfig, setSortConfig] = useState<{ key: keyof PredictionData; direction: 'asc' | 'desc' }>({
    key: 'TARGET',
    direction: 'desc'
  });
  
  const itemsPerPage = 10;

  // Filter data based on search query
  const filteredData = useMemo(() => {
    return data.filter(item => 
      item.SK_ID_CURR.toLowerCase().includes(searchQuery.toLowerCase())
    );
  }, [data, searchQuery]);

  // Sort data based on current sort configuration
  const sortedData = useMemo(() => {
    return [...filteredData].sort((a, b) => {
      if (sortConfig.key === 'TARGET') {
        return sortConfig.direction === 'asc' 
          ? a.TARGET - b.TARGET
          : b.TARGET - a.TARGET;
      } else {
        return sortConfig.direction === 'asc'
          ? a.SK_ID_CURR.localeCompare(b.SK_ID_CURR)
          : b.SK_ID_CURR.localeCompare(a.SK_ID_CURR);
      }
    });
  }, [filteredData, sortConfig]);

  // Calculate pagination
  const totalPages = Math.ceil(sortedData.length / itemsPerPage);
  const startIndex = (currentPage - 1) * itemsPerPage;
  const paginatedData = sortedData.slice(startIndex, startIndex + itemsPerPage);

  // Handle sorting
  const requestSort = (key: keyof PredictionData) => {
    let direction: 'asc' | 'desc' = 'asc';
    if (sortConfig.key === key && sortConfig.direction === 'asc') {
      direction = 'desc';
    }
    setSortConfig({ key, direction });
  };

  // Get risk level based on prediction value
  const getRiskLevel = (value: number) => {
    if (value < 0.2) return { label: "Low Risk", color: "bg-green-100 text-green-800" };
    if (value < 0.5) return { label: "Medium Risk", color: "bg-yellow-100 text-yellow-800" };
    return { label: "High Risk", color: "bg-red-100 text-red-800" };
  };

  return (
    <Card className="w-full">
      <CardHeader>
        <CardTitle className="text-2xl font-bold">Loan Default Predictions</CardTitle>
        <CardDescription>
          Probability of default for loan applicants (higher values indicate higher risk)
        </CardDescription>
        
        <div className="flex flex-col sm:flex-row gap-4 mt-4">
          <div className="relative flex-1">
            <Search className="absolute left-2.5 top-2.5 h-4 w-4 text-muted-foreground" />
            <Input
              placeholder="Search by applicant ID..."
              value={searchQuery}
              onChange={(e) => {
                setSearchQuery(e.target.value);
                setCurrentPage(1); // Reset to first page on search
              }}
              className="pl-8"
            />
          </div>
          <Button variant="outline" className="flex items-center gap-2">
            <SlidersHorizontal className="h-4 w-4" />
            <span>Filters</span>
          </Button>
        </div>
      </CardHeader>
      
      <CardContent>
        <div className="rounded-md border">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead 
                  className="cursor-pointer hover:bg-muted/50"
                  onClick={() => requestSort('SK_ID_CURR')}
                >
                  Applicant ID
                  {sortConfig.key === 'SK_ID_CURR' && (
                    <span className="ml-1">
                      {sortConfig.direction === 'asc' ? '↑' : '↓'}
                    </span>
                  )}
                </TableHead>
                <TableHead 
                  className="text-right cursor-pointer hover:bg-muted/50"
                  onClick={() => requestSort('TARGET')}
                >
                  Default Probability
                  {sortConfig.key === 'TARGET' && (
                    <span className="ml-1">
                      {sortConfig.direction === 'asc' ? '↑' : '↓'}
                    </span>
                  )}
                </TableHead>
                <TableHead className="text-right">Risk Level</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {paginatedData.length > 0 ? (
                paginatedData.map((item) => {
                  const riskLevel = getRiskLevel(item.TARGET);
                  return (
                    <TableRow key={item.SK_ID_CURR}>
                      <TableCell className="font-medium">{item.SK_ID_CURR}</TableCell>
                      <TableCell className="text-right">
                        {(item.TARGET * 100).toFixed(2)}%
                      </TableCell>
                      <TableCell className="text-right">
                        <Badge className={cn("ml-auto", riskLevel.color)}>
                          {riskLevel.label}
                        </Badge>
                      </TableCell>
                    </TableRow>
                  );
                })
              ) : (
                <TableRow>
                  <TableCell colSpan={3} className="text-center py-6 text-muted-foreground">
                    No results found
                  </TableCell>
                </TableRow>
              )}
            </TableBody>
          </Table>
        </div>
        
        {totalPages > 1 && (
          <div className="flex items-center justify-between mt-4">
            <div className="text-sm text-muted-foreground">
              Showing <strong>{startIndex + 1}</strong> to{" "}
              <strong>{Math.min(startIndex + itemsPerPage, sortedData.length)}</strong> of{" "}
              <strong>{sortedData.length}</strong> results
            </div>
            <Pagination>
              <Button
                variant="outline"
                size="icon"
                onClick={() => setCurrentPage(1)}
                disabled={currentPage === 1}
              >
                <ChevronsLeft className="h-4 w-4" />
              </Button>
              <Button
                variant="outline"
                size="icon"
                onClick={() => setCurrentPage(prev => Math.max(1, prev - 1))}
                disabled={currentPage === 1}
              >
                <ChevronLeft className="h-4 w-4" />
              </Button>
              <span className="flex items-center gap-1 text-sm mx-4">
                Page <strong>{currentPage}</strong> of <strong>{totalPages}</strong>
              </span>
              <Button
                variant="outline"
                size="icon"
                onClick={() => setCurrentPage(prev => Math.min(totalPages, prev + 1))}
                disabled={currentPage === totalPages}
              >
                <ChevronRight className="h-4 w-4" />
              </Button>
              <Button
                variant="outline"
                size="icon"
                onClick={() => setCurrentPage(totalPages)}
                disabled={currentPage === totalPages}
              >
                <ChevronsRight className="h-4 w-4" />
              </Button>
            </Pagination>
          </div>
        )}
      </CardContent>
    </Card>
  );
}

