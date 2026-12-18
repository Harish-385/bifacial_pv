/** Static 2D schematic, shown when WebGL is unavailable. Solid fills only. */
export function SchematicSvg({ outage }: { outage: boolean }) {
  const rearPath = outage ? "#2dd4bf" : "#60a5fa";
  return (
    <svg viewBox="0 0 460 255" width="100%" height="100%" aria-hidden="true" className="schem-svg">
      <circle cx="62" cy="46" r="29" fill="#f59e0b" opacity="0.14" />
      <circle cx="62" cy="46" r="20" fill="#f59e0b" />
      <text x="62" y="90" textAnchor="middle" fill="#fcd34d" fontSize="10.5" fontWeight="600">
        Front POA
      </text>
      <line x1="84" y1="54" x2="152" y2="95" stroke="#fbbf24" strokeWidth="2" strokeDasharray="4 3" />
      <line x1="80" y1="64" x2="144" y2="110" stroke="#fbbf24" strokeWidth="2" strokeDasharray="4 3" />

      <rect x="20" y="206" width="420" height="30" rx="6" fill="#1a2740" stroke="rgba(148,163,184,0.25)" />
      <text x="160" y="225" textAnchor="middle" fill="#94a3b8" fontSize="10.5">
        Ground-reflected light
      </text>
      <line x1="115" y1="204" x2="155" y2="145" stroke="#cbd5e1" strokeWidth="2" strokeDasharray="4 3" />
      <line x1="200" y1="204" x2="178" y2="145" stroke="#cbd5e1" strokeWidth="2" strokeDasharray="4 3" />

      <g transform="translate(168, 118) rotate(-26)">
        <rect x="-56" y="-8" width="112" height="16" rx="3" fill="#1e40af" stroke="#93c5fd" strokeWidth="1.25" />
        <path d="M-28 -8V8M0 -8V8M28 -8V8" stroke="#93c5fd" strokeOpacity="0.45" strokeWidth="1" />
        <line x1="-52" y1="8" x2="52" y2="8" stroke={rearPath} strokeWidth="2.5" />
      </g>
      <line x1="168" y1="126" x2="168" y2="206" stroke="#64748b" strokeWidth="4" />

      <rect
        x="248"
        y="22"
        width="192"
        height="62"
        rx="10"
        fill={outage ? "rgba(220, 60, 61, 0.16)" : "rgba(37, 125, 224, 0.18)"}
        stroke={outage ? "#f87171" : "#60a5fa"}
        strokeWidth="1.2"
      />
      <text x="262" y="44" fill={outage ? "#fca5a5" : "#93c5fd"} fontSize="11" fontWeight="700">
        {outage ? "REAR SENSOR: OFFLINE" : "REAR SENSOR: ONLINE"}
      </text>
      <text x="262" y="62" fill="#cbd5e1" fontSize="10.2">
        {outage ? "RF virtual sensor fills the gap" : "Rear pyranometer reading"}
      </text>
      <text x="262" y="76" fill="#94a3b8" fontSize="9.5">
        {outage ? "Model C (predicted rear)" : "Model B (measured rear)"}
      </text>

      <rect x="248" y="104" width="192" height="86" rx="10" fill="rgba(15, 143, 116, 0.16)" stroke="#2dd4bf" strokeWidth="1.2" />
      <text x="262" y="125" fill="#5eead4" fontSize="11" fontWeight="700">
        POWER &amp; 90% CONFORMAL BAND
      </text>
      <text x="262" y="144" fill="#e2e8f0" fontSize="10.2">
        Front POA + solar geometry + met
      </text>
      <text x="262" y="160" fill="#e2e8f0" fontSize="10.2">
        XGBoost power → [lo, hi] kW
      </text>
      <line x1="215" y1="120" x2="246" y2="138" stroke="#94a3b8" strokeWidth="1.6" strokeDasharray="3 3" />
    </svg>
  );
}
