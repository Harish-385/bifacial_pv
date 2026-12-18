import { useEffect, type ReactNode } from "react";
import { BrowserRouter, Route, Routes, useLocation } from "react-router-dom";
import { Navbar } from "./components/Navbar";
import { DataExplorerPage } from "./pages/DataExplorerPage";
import { ExperimentsPage } from "./pages/ExperimentsPage";
import { LandingPage } from "./pages/LandingPage";
import { OverviewPage } from "./pages/OverviewPage";
import { PowerUncertaintyPage } from "./pages/PowerUncertaintyPage";
import { RearPredictionPage } from "./pages/RearPredictionPage";

const PAGE_TITLES: Record<string, string> = {
  "/": "Bifacial PV — Rear Irradiance & Power Uncertainty",
  "/dashboard": "Dashboard · Bifacial PV Analytics",
  "/data": "Data Explorer · Bifacial PV Analytics",
  "/rear": "Rear Prediction · Bifacial PV Analytics",
  "/power": "Power & Uncertainty · Bifacial PV Analytics",
  "/experiments": "Experiments · Bifacial PV Analytics",
};

/** Route changes start at the top of the new page and update the tab title. */
function RouteEffects() {
  const { pathname } = useLocation();
  useEffect(() => {
    window.scrollTo({ top: 0, left: 0, behavior: "auto" });
    document.title = PAGE_TITLES[pathname] ?? PAGE_TITLES["/"];
  }, [pathname]);
  return null;
}

function DashboardFrame({ children }: { children: ReactNode }) {
  return (
    <main id="main" className="page-container">
      {children}
    </main>
  );
}

export function App() {
  return (
    <BrowserRouter>
      <RouteEffects />
      <a href="#main" className="skip-link">
        Skip to content
      </a>
      <div className="app-shell">
        <Navbar />
        <Routes>
          <Route path="/" element={<LandingPage />} />
          <Route
            path="/dashboard"
            element={
              <DashboardFrame>
                <OverviewPage />
              </DashboardFrame>
            }
          />
          <Route
            path="/data"
            element={
              <DashboardFrame>
                <DataExplorerPage />
              </DashboardFrame>
            }
          />
          <Route
            path="/rear"
            element={
              <DashboardFrame>
                <RearPredictionPage />
              </DashboardFrame>
            }
          />
          <Route
            path="/power"
            element={
              <DashboardFrame>
                <PowerUncertaintyPage />
              </DashboardFrame>
            }
          />
          <Route
            path="/experiments"
            element={
              <DashboardFrame>
                <ExperimentsPage />
              </DashboardFrame>
            }
          />
        </Routes>

        <footer className="app-footer">
          <div className="app-footer-inner">
            <span>Bifacial PV Research Platform · NREL BEST Field Row 9</span>
            <span>PostgreSQL · FastAPI · React + Recharts · Conformal UQ</span>
          </div>
        </footer>
      </div>
    </BrowserRouter>
  );
}

export default App;
