export interface UploadIconProps {
  size?: number;
  strokeColor?: string;
  strokeWidth?: number;
}

export function LogoIcon() {
  return (
    <svg width="48" height="48" viewBox="0 0 48 48" aria-hidden="true">
      <rect
        x="8"
        y="5"
        width="32"
        height="38"
        rx="10"
        fill="#fff"
        stroke="#3B2A4A"
        strokeWidth="2.5"
      />
      <circle cx="18" cy="22" r="2.5" fill="#3B2A4A" />
      <circle cx="30" cy="22" r="2.5" fill="#3B2A4A" />
      <path
        d="M19 29q5 5 10 0"
        fill="none"
        stroke="#3B2A4A"
        strokeWidth="2.5"
        strokeLinecap="round"
      />
      <circle cx="14" cy="28" r="3" fill="#FFB8CF" />
      <circle cx="34" cy="28" r="3" fill="#FFB8CF" />
    </svg>
  );
}

export function HeroMascot() {
  return (
    <svg
      width="220"
      height="150"
      viewBox="0 0 220 150"
      className="hero-mascot"
      aria-hidden="true"
    >
      <ellipse cx="110" cy="138" rx="86" ry="9" fill="#F6D5E2" />
      <g transform="rotate(-8 70 75)">
        <rect
          x="34"
          y="24"
          width="74"
          height="100"
          rx="16"
          fill="#fff"
          stroke="#3B2A4A"
          strokeWidth="3"
        />
        <circle cx="58" cy="66" r="4" fill="#3B2A4A" />
        <circle cx="84" cy="66" r="4" fill="#3B2A4A" />
        <path
          d="M62 80q9 10 18 0"
          fill="none"
          stroke="#3B2A4A"
          strokeWidth="3"
          strokeLinecap="round"
        />
        <circle cx="50" cy="80" r="6" fill="#FFB8CF" />
        <circle cx="92" cy="80" r="6" fill="#FFB8CF" />
        <path d="M50 42h42" stroke="#D9CCF5" strokeWidth="6" strokeLinecap="round" />
      </g>
      <g transform="rotate(8 150 85)">
        <rect
          x="118"
          y="46"
          width="70"
          height="80"
          rx="18"
          fill="#D9CCF5"
          stroke="#3B2A4A"
          strokeWidth="3"
        />
        <path
          d="M140 46v-8a6 6 0 0 1 6-6h14a6 6 0 0 1 6 6v8"
          fill="none"
          stroke="#3B2A4A"
          strokeWidth="3"
        />
        <circle cx="140" cy="82" r="4" fill="#3B2A4A" />
        <circle cx="166" cy="82" r="4" fill="#3B2A4A" />
        <path
          d="M144 96q9 10 18 0"
          fill="none"
          stroke="#3B2A4A"
          strokeWidth="3"
          strokeLinecap="round"
        />
      </g>
      <path d="M112 14c-8-12-24 0 0 16 24-16 8-28 0-16z" fill="#E4578C" />
    </svg>
  );
}

export function UploadIcon({
  size = 36,
  strokeColor = "#B4356F",
  strokeWidth = 2,
}: UploadIconProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke={strokeColor}
      strokeWidth={strokeWidth}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <path d="M12 16V4M7 9l5-5 5 5M4 20h16" />
    </svg>
  );
}

export function TrashIcon() {
  return (
    <svg
      width="20"
      height="20"
      viewBox="0 0 24 24"
      fill="none"
      stroke="#8f2557"
      strokeWidth="2"
      strokeLinecap="round"
      aria-hidden="true"
    >
      <path d="M4 7h16M10 11v6M14 11v6M6 7l1 13h10l1-13M9 7V4h6v3" />
    </svg>
  );
}
