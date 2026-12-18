import { useEffect, useState } from "react";
import { NavLink } from "react-router-dom";
import {
  BarChart3,
  Database,
  Home,
  LayoutDashboard,
  Menu,
  Sun,
  X,
  Zap,
} from "lucide-react";
import { api } from "../api";

/** Brand mark: sun, a tilted bifacial module on its post, and the ground. */
export function BrandMark({ size = 20 }: { size?: number }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={2}
      strokeLinecap="round"
      aria-hidden="true"
    >
      <circle cx="8" cy="7" r="2.5" />
      <path d="M4.5 15.5L20 10M12 13v8M8.5 21h7" />
    </svg>
  );
}

const NAV_ITEMS = [
  { to: "/", label: "Home", icon: Home },
  { to: "/dashboard", label: "Dashboard", icon: LayoutDashboard },
  { to: "/data", label: "Data Explorer", icon: Database },
  { to: "/rear", label: "Rear Prediction", icon: Sun },
  { to: "/power", label: "Power & Uncertainty", icon: Zap },
  { to: "/experiments", label: "Experiments", icon: BarChart3 },
];

export function Navbar() {
  const [menuOpen, setMenuOpen] = useState(false);
  const [apiState, setApiState] = useState<"checking" | "ok" | "offline">("checking");

  useEffect(() => {
    let active = true;
    api
      .health()
      .then((res) => {
        if (active) setApiState(res.status === "ok" ? "ok" : "offline");
      })
      .catch(() => {
        if (active) setApiState("offline");
      });
    return () => {
      active = false;
    };
  }, []);

  return (
    <header className="navbar">
      <div className="navbar-inner">
        <NavLink to="/" className="brand" onClick={() => setMenuOpen(false)}>
          <span className="brand-badge">
            <BrandMark />
          </span>
          <span>
            Bifacial PV Analytics
            <span className="brand-sub">NREL BEST Row 9</span>
          </span>
        </NavLink>

        <button
          type="button"
          className="mobile-menu-btn"
          aria-label="Toggle navigation menu"
          aria-expanded={menuOpen}
          aria-controls="primary-nav"
          onClick={() => setMenuOpen((o) => !o)}
        >
          {menuOpen ? <X size={19} /> : <Menu size={19} />}
        </button>

        <div id="primary-nav" className={`nav-right${menuOpen ? " open" : ""}`}>
          <nav className="nav-links" aria-label="Main navigation">
            {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
              <NavLink
                key={to}
                to={to}
                end={to === "/"}
                onClick={() => setMenuOpen(false)}
                className={({ isActive }) =>
                  `nav-link${isActive ? " active" : ""}`
                }
              >
                <Icon size={15} />
                <span>{label}</span>
              </NavLink>
            ))}
          </nav>

          <div
            className="nav-status"
            role="status"
            title={
              apiState === "ok"
                ? "FastAPI & PostgreSQL connected"
                : apiState === "offline"
                  ? "Backend API unreachable — start uvicorn/docker"
                  : "Checking backend connection"
            }
          >
            <span
              className={`status-dot${
                apiState === "ok"
                  ? " ok"
                  : apiState === "offline"
                    ? " offline"
                    : ""
              }`}
            />
            <span>
              {apiState === "ok"
                ? "API Online"
                : apiState === "offline"
                  ? "API Offline"
                  : "Checking..."}
            </span>
          </div>
        </div>
      </div>
    </header>
  );
}
