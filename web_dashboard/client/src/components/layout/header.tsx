import { BarChart3, Linkedin } from "lucide-react";
import { Button } from "@/components/ui/button";

export default function Header() {
  return (
    <header className="sticky top-0 z-50 w-full border-b border-border bg-card/95 backdrop-blur supports-[backdrop-filter]:bg-card/60">
      <div className="container mx-auto flex h-14 max-w-screen-2xl items-center px-4">
        <div className="flex items-center space-x-2">
          <div className="w-8 h-8 gradient-bg rounded-lg flex items-center justify-center">
            <BarChart3 className="w-4 h-4 text-primary-foreground" />
          </div>
          <div className="flex flex-col">
            <h1 className="text-sm font-semibold text-foreground">Home Credit Default Risk</h1>
            <p className="text-xs text-muted-foreground">ML Portfolio Dashboard</p>
          </div>
        </div>
        <nav className="ml-auto flex items-center space-x-4">
          <Button 
            variant="ghost" 
            size="sm" 
            data-testid="button-linkedin"
            onClick={() => window.open('https://www.linkedin.com/in/julián-lópez-82a3a432a/', '_blank')}
          >
            <Linkedin className="w-4 h-4 mr-2" />
            LinkedIn
          </Button>
        </nav>
      </div>
    </header>
  );
}
