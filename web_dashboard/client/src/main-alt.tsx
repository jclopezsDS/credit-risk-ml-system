import { createRoot } from "react-dom/client";
import "./index.css";

function SimpleApp() {
  return (
    <div className="min-h-screen bg-background font-sans antialiased p-8">
      <h1 className="text-3xl font-bold mb-4">Home Credit Default Risk Dashboard</h1>
      <p className="text-lg">Testing alternative entry point</p>
    </div>
  );
}

createRoot(document.getElementById("root")!).render(<SimpleApp />);
